// SPDX-License-Identifier: Apache-2.0
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPE = "MossLoomApply";
const owners = new WeakMap();
const hooked = new WeakSet();
const widget = (node, name) => node?.widgets?.find(w => w.name === name);
const selectedTable = node => widget(node, "table")?.value;
const isLoom = node => (node?.comfyClass ?? node?.type) === TYPE;

// A legacy DOM widget owns the textarea. Nodes 2.0 renders a separate Vue
// element, so identify the node through its own graph, never by its title.
function owner(input) {
    if (!(input instanceof HTMLTextAreaElement)) return;
    const classic = owners.get(input);
    if (classic) return classic;
    const container = input.closest("[data-node-id]");
    const id = container?.dataset.nodeId;
    const graph = app.canvas?.graph ?? app.graph;
    if (id != null) {
        const node = graph?.getNodeById?.(id) ?? graph?.getNodeById?.(Number(id));
        const field = input.closest("[data-widget-name]")?.dataset.widgetName;
        if (isLoom(node) && (field === "keywords" || (!field && container.querySelectorAll("textarea").length === 1)))
            return node;
    }
    return graph?.nodes?.find(node => isLoom(node) && elementFor(node) === input);
}

function elementFor(node) {
    const w = widget(node, "keywords");
    const el = w?.element ?? w?.inputEl;
    return el instanceof HTMLTextAreaElement ? el : el?.querySelector?.("textarea");
}

function visibleInput(node) {
    const classic = elementFor(node);
    if (classic?.isConnected && classic.getClientRects().length) return classic;
    for (const el of document.querySelectorAll("[data-node-id] textarea")) {
        if (owner(el) === node && el.getClientRects().length) return el;
    }
}

const style = document.createElement("style");
style.textContent = [
    ".loom-keys{position:fixed;z-index:100500;overflow:hidden;color:#eef5fa;background:#182129;border:1px solid #455766;border-radius:9px;box-shadow:0 9px 28px #0007;font:13px/1.5 system-ui,sans-serif;color-scheme:dark}",
    ".loom-keys header,.loom-keys footer{padding:6px 11px;color:#9eb7c0;font-size:11px}",
    ".loom-keys header{color:#83e3cc;border-bottom:1px solid #34404b;overflow-wrap:anywhere}",
    ".loom-keys footer{border-top:1px solid #34404b}",
    ".loom-keys [role=listbox]{max-height:210px;overflow:auto;overscroll-behavior:contain}",
    ".loom-keys [role=option]{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:6px 11px;cursor:pointer}",
    ".loom-keys [role=option][aria-selected=true]{background:#215e59;color:white}",
    ".loom-keys span{overflow:hidden;white-space:nowrap;text-overflow:ellipsis}",
    ".loom-keys small{flex:none;color:#b8d7de;font-variant-numeric:tabular-nums}",
    // Some Vue tag completers attach to all textareas even when this widget opts out.
    "body:has(textarea[data-loom-keywords]:focus) > .jupo-tagcomplete{display:none!important}"
].join("\n");
document.head.append(style);

function part(tag, parent, text = "") {
    const el = document.createElement(tag);
    el.textContent = text;
    parent.append(el);
    return el;
}

const normalize = text => text.trim().replace(/^@/, "").trim().toLowerCase().replace(/[_\s]+/g, " ").trim();

// Replace only the keyword under the caret, retaining whitespace, separators
// and any other keywords, including those on the following lines.
function token(input) {
    const text = input.value;
    const pos = input.selectionStart;
    const left = text.slice(0, pos);
    const start = Math.max(left.lastIndexOf(","), left.lastIndexOf("\n")) + 1;
    const raw = text.slice(start).split(/[,\n]/, 1)[0];
    const from = start + raw.length - raw.trimStart().length;
    const term = raw.trim();
    return {from, to: from + term.length, at: term.startsWith("@"),
            query: term === "YOUR_KEYWORD" ? "" : normalize(term)};
}

let active;
function close() {
    if (!active) return;
    active.request.abort();
    if (document.activeElement !== active.input) delete active.input.dataset.loomKeywords;
    active.popup.remove();
    active = undefined;
}

function valid(s) {
    return s === active && s.input.isConnected && selectedTable(s.node) === s.table
        && (document.activeElement === s.input || s.browse);
}

function position(s) {
    if (!valid(s)) return close();
    const box = s.input.getBoundingClientRect();
    if (!box.width || !box.height || box.top > innerHeight || box.bottom < 0) return close();
    const width = Math.min(innerWidth - 16, Math.max(305, Math.min(490, box.width)));
    const below = innerHeight - box.bottom - 12;
    const above = box.top - 12;
    const up = below < 285 && above > below;
    s.popup.style.width = width + "px";
    s.popup.style.left = Math.max(6, Math.min(box.left, innerWidth - width - 10)) + "px";
    s.list.style.maxHeight = Math.max(34, Math.min(210, (up ? above : below) - 72)) + "px";
    s.popup.style.top = (up ? Math.max(6, box.top - s.popup.offsetHeight - 5) : box.bottom + 5) + "px";
}

function highlight(s, i) {
    const items = s.list.children;
    if (!items.length) return;
    items[s.index]?.setAttribute("aria-selected", "false");
    s.index = (i + items.length) % items.length;
    const row = items[s.index];
    row.setAttribute("aria-selected", "true");
    const top = row.getBoundingClientRect().top - s.list.getBoundingClientRect().top;
    if (top < 0) s.list.scrollTop += top;
    if (top + row.offsetHeight > s.list.clientHeight)
        s.list.scrollTop += top + row.offsetHeight - s.list.clientHeight;
}

function insert(s, index) {
    if (!valid(s)) return close();
    const item = s.matches[index];
    if (!item) return;
    const input = s.input;
    const {from, to, at} = token(input);
    const value = at && !item.name.startsWith("@") ? "@" + item.name : item.name;
    // Native input notifies both the classic widget and Vue's v-model.
    s.inserting = true;
    input.focus({preventScroll: true});
    input.setRangeText(value, from, to, "end");
    input.dispatchEvent(new Event("input", {bubbles: true}));
    close();
}

function render(s) {
    if (active !== s) return;
    if (!valid(s)) return close();
    if (!s.rows) return position(s);
    const {query, at} = token(s.input);
    const key = s.browse ? "" : query;
    const exact = [], prefix = [], other = [];
    for (const row of s.rows) {
        if (row.key === key) exact.push(row);
        else if (row.key.startsWith(key)) prefix.push(row);
        else if (row.key.includes(key)) other.push(row);
    }
    const total = exact.length + prefix.length + other.length;
    s.matches = exact.concat(prefix, other).slice(0, 80);
    s.header.textContent = s.info + "    ·    " + total.toLocaleString() + " / " + s.rows.length.toLocaleString() + " 件";
    s.list.replaceChildren();
    s.list.scrollTop = 0;
    s.index = -1;
    for (const [index, item] of s.matches.entries()) {
        const option = part("div", s.list);
        option.setAttribute("role", "option");
        option.title = item.name;
        const name = at && !item.name.startsWith("@") ? "@" + item.name : item.name;
        part("span", option, name);
        part("small", option, item.count.toLocaleString() + " 枚");
        option.onpointermove = () => { if (index !== s.index) highlight(s, index); };
        option.onclick = () => insert(s, index);
    }
    s.footer.textContent = total ? (total > 80 ? "上位 80 件  ·  " : "") + "↑↓ 選択   Enter / Tab 確定   Esc 閉じる"
        : "該当する登録名がありません。Ctrl + Space で一覧";
    position(s);
    highlight(s, 0);
}

async function open(input, node, browse = false) {
    const table = selectedTable(node);
    if (active?.input === input && active.table === table) {
        if (active.inserting) return;
        active.browse = browse;
        render(active);
        return;
    }
    close();
    if (!table || table === "(none)" || typeof table !== "string" || input.readOnly || input.disabled) return;
    input.dataset.loomKeywords = "1";
    const popup = part("div", document.body);
    popup.className = "loom-keys";
    popup.onmousedown = event => event.preventDefault();
    popup.onwheel = event => event.stopPropagation();
    const s = active = {
        input, node, table, browse, popup, request: new AbortController(),
        header: part("header", popup, "辞書を読み込み中…"),
        list: part("div", popup), footer: part("footer", popup),
        matches: [], index: -1,
    };
    s.list.setAttribute("role", "listbox");
    s.list.setAttribute("aria-label", "登録名と学習枚数");
    position(s);
    try {
        const response = await api.fetchApi("/moss_loom/keywords?table=" + encodeURIComponent(table),
            {signal: s.request.signal, cache: "no-store"});
        const data = await response.json();
        if (s !== active) return;
        if (!response.ok || !Array.isArray(data.names)) {
            s.header.textContent = data.error || "辞書の読み込みに失敗しました。";
            return position(s);
        }
        s.rows = data.names.map((name, i) => ({name, key: normalize(name), count: data.counts[i]}));
        s.rows.sort((a, b) => b.count - a.count);
        s.info = [data.variant, "K=" + data.vectors].filter(Boolean).join("    ·    ");
        render(s);
    } catch (error) {
        if (s !== active || error.name === "AbortError") return;
        s.header.textContent = "候補を取得できません。ComfyUI を再起動して画面を更新してください。";
        position(s);
    }
}

function update(event) {
    if (event.isComposing || active?.inserting) return;
    const input = event.target;
    if (document.activeElement !== input) return;
    const node = owner(input);
    if (node) open(input, node);
}
for (const name of ["focusin", "click", "input", "compositionend"]) {
    document.addEventListener(name, update, true);
}

document.addEventListener("keydown", event => {
    if (event.isComposing || event.keyCode === 229) return;
    const input = event.target;
    if (event.ctrlKey && event.code === "Space") {
        const node = owner(input);
        if (node) {
            event.preventDefault();
            event.stopPropagation();
            open(input, node, true);
        }
        return;
    }
    const s = active;
    if (s?.browse && event.key === "Escape" && s.input !== input) return close();
    if (!s || s.input !== input || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
    if (!valid(s)) return close();
    if (event.key === "Escape") close();
    else if (!s.matches.length) {
        if (["Enter", "Tab", "ArrowDown", "ArrowUp"].includes(event.key)) event.stopPropagation();
        return;
    }
    else if (event.key === "ArrowDown") highlight(s, s.index + 1);
    else if (event.key === "ArrowUp") highlight(s, s.index - 1);
    else if (event.key === "Enter" || event.key === "Tab") insert(s, s.index);
    else return;
    event.preventDefault();
    event.stopPropagation();
}, true);

document.addEventListener("keyup", event => {
    if (active && ["Home", "End", "ArrowLeft", "ArrowRight"].includes(event.key)) update(event);
}, true);
document.addEventListener("focusout", event => {
    if (event.target instanceof HTMLTextAreaElement) delete event.target.dataset.loomKeywords;
    if (active?.input === event.target && !active.inserting) close();
}, true);
document.addEventListener("pointerdown", event => {
    if (active && active.input !== event.target && !active.popup.contains(event.target)) close();
}, true);
document.addEventListener("scroll", event => {
    if (active && event.target !== active.input && !active.popup.contains(event.target)) close();
}, true);
document.addEventListener("wheel", event => {
    if (active && !active.popup.contains(event.target) && event.target !== active.input) close();
}, {capture: true, passive: true});
window.addEventListener("blur", close);
window.addEventListener("resize", close);

app.registerExtension({
    name: "MossLoom.KeywordCompletion",
    nodeCreated(node) {
        if (!isLoom(node)) return;
        const input = elementFor(node);
        if (input) owners.set(input, node);
        const table = widget(node, "table");
        if (!table || hooked.has(table)) return;
        hooked.add(table);
        const previous = table.callback;
        table.callback = function (...args) {
            const result = previous?.apply(this, args);
            if (active?.node === node) close();
            if (node.graph && !app.configuringGraph) {
                requestAnimationFrame(() => {
                    const field = visibleInput(node);
                    if (field && (!active || active.node === node)) open(field, node, true);
                });
            }
            return result;
        };
        const remove = node.onRemoved;
        node.onRemoved = function (...args) {
            if (active?.node === node) close();
            return remove?.apply(this, args);
        };
    },
});
