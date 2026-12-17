// Creates spec/index.html from core/protocol.md and spec-template.html.
//
//   node tools/build_spec.js
//
// It understands the Markdown that protocol.md uses, not all of Markdown.

import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const SOURCE = new URL("../../core/protocol.md", import.meta.url);
const TEMPLATE = new URL("spec-template.html", import.meta.url);
export const OUTPUT = new URL("../spec/index.html", import.meta.url);

const CORE = "https://github.com/mdtanrikulu/LoRa-Voice/blob/main/core/";
const FILES = /^(protocol\.md|test-vectors\.json|session-scenarios\.json|models\.json|schema\/)$/;
const LIST_ITEM = /^(- |\d+\. )/;

const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const anchor = (number) => `section-${number.replace(".", "-")}`;
const indentation = (line) => line.length - line.trimStart().length;

function code(text) {
  const html = `<code>${escape(text)}</code>`;
  const file = text.replace(/^core\//, "");
  return FILES.test(file) || file === "README.md" ? `<a href="${CORE}${file}">${html}</a>` : html;
}

export function inline(text) {
  const codes = [];
  const marked = text.replace(/`([^`]+)`/g, (_, content) => `\0${codes.push(code(content)) - 1}\0`);
  return escape(marked)
    .replace(/\[([^\]]+)\]\((https:[^)]+)\)/g, '<a href="$2">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\s][^*]*)\*/g, "<em>$1</em>")
    .replace(/\b(MUST NOT|MUST|SHOULD NOT|SHOULD|MAY|RECOMMENDED)\b/g, '<b class="key">$1</b>')
    .replace(/\b[Ss]ections? \d(\.\d)?( and \d(\.\d)?)?/g, (reference) =>
      reference.includes(" and ")
        ? reference.replace(/\d(\.\d)?/g, (number) => `<a href="#${anchor(number)}">${number}</a>`)
        : `<a href="#${anchor(reference.split(" ")[1])}">${reference}</a>`,
    )
    .replace(/\0(\d+)\0/g, (_, index) => codes[index]);
}

function table(head, rows) {
  const row = (cells, tag) => `<tr>${cells.map((cell) => `<${tag}>${inline(cell)}</${tag}>`).join("")}</tr>`;
  return (
    `<div class="scroll" tabindex="0" role="group" aria-label="Table"><table>\n<thead>${row(head, "th")}</thead>\n` +
    `<tbody>\n${rows.map((cells) => row(cells, "td")).join("\n")}\n</tbody></table></div>`
  );
}

/** The packet layouts are columns of plain text. The positions of the headings tell where columns start. */
function layoutTable([head, ...rows]) {
  const starts = [...head.matchAll(/\S+/g)].map((match) => match.index);
  const cut = (line) => starts.map((start, i) => line.slice(start, starts[i + 1]).trim());
  return table(cut(head), rows.map(cut));
}

const tableRow = (line) => line.slice(1, -1).split("|").map((cell) => cell.trim());

/** Returns a list of { html, heading, drawing }; the last two only where they apply. */
export function blocks(lines) {
  const result = [];
  let at = 0;
  const takeWhile = (test) => {
    const from = at;
    while (at < lines.length && test(lines[at], at - from)) at += 1;
    return lines.slice(from, at);
  };

  while (at < lines.length) {
    const line = lines[at];
    if (line.trim() === "") {
      at += 1;
    } else if (line.startsWith("```")) {
      at += 1;
      const content = takeWhile((l) => l !== "```");
      at += 1;
      if (content[0].startsWith("Offset ")) result.push({ html: layoutTable(content) });
      else result.push({ html: `<pre tabindex="0">${escape(content.join("\n"))}</pre>`, drawing: /[─▶]/.test(content.join()) });
    } else if (line.startsWith("#")) {
      at += 1;
      const [, marks, number, title] = line.match(/^(#+) (?:(\d[\d.]*?)\.? )?(.+)$/);
      result.push({ html: "", heading: { level: marks.length, number, title } });
    } else if (line.startsWith("|")) {
      const [head, , ...rows] = takeWhile((l) => l.startsWith("|")).map(tableRow);
      result.push({ html: table(head, rows) });
    } else if (LIST_ITEM.test(line)) {
      const ordered = /^\d/.test(line);
      const items = [];
      while (at < lines.length && LIST_ITEM.test(lines[at]) && /^\d/.test(lines[at]) === ordered) {
        const width = lines[at].match(LIST_ITEM)[0].length;
        const item = takeWhile((l, n) => n === 0 || l.trim() === "" || indentation(l) >= width);
        const content = blocks(item.map((l) => l.slice(width))).map((block) => block.html);
        content[0] = content[0].replace(/^<p>|<\/p>$/g, "");
        items.push(`<li>${content.join("\n")}</li>`);
      }
      const tag = ordered ? "ol" : "ul";
      result.push({ html: `<${tag}>\n${items.join("\n")}\n</${tag}>` });
    } else {
      const paragraph = takeWhile((l, n) => n === 0 || (l.trim() !== "" && !/^(- |1\. |```|\||#)/.test(l)));
      result.push({ html: `<p>${inline(paragraph.map((l) => l.trim()).join(" "))}</p>` });
    }
  }
  return result;
}

export function build(source = readFileSync(SOURCE, "utf8"), template = readFileSync(TEMPLATE, "utf8")) {
  const figures = new Map();
  const page = template.replace(/<!-- figure ([\d.]+) -->\n([^]*?)<!-- end -->\n/g, (_, number, html) => {
    figures.set(number, html.trim());
    return "";
  });

  const contents = [];
  const text = [];
  let pending = null;
  const placeFigure = () => {
    if (pending) text.push(pending);
    pending = null;
  };
  let open = false;
  for (const { html, heading, drawing } of blocks(source.trimEnd().split("\n"))) {
    if (heading?.level === 1) continue;
    if (heading) {
      placeFigure();
      const { level, number, title } = heading;
      const link = `<a href="#${anchor(number)}"><span>${number}</span> ${inline(title)}</a>`;
      if (level === 2) text.push(`${open ? "</section>\n" : ""}<section>`);
      open = true;
      text.push(`<h${level} id="${anchor(number)}">${link}</h${level}>`);
      contents.push(`<li class="level-${level}">${link}</li>`);
      pending = figures.get(number) ?? null;
      figures.delete(number);
    } else if (drawing && pending) {
      placeFigure();
    } else {
      text.push(html);
    }
  }
  placeFigure();
  if (figures.size > 0) throw new Error(`no section for the figures ${[...figures.keys()]}`);
  return page
    .replace("<!-- contents -->", () => contents.join("\n"))
    .replace("<!-- text -->", () => `${text.join("\n")}\n</section>`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  writeFileSync(OUTPUT, build());
}
