// HTML to text without a DOM, in time linear in the page: every pattern stops at the next "<" or
// at a closer it finds once, so a hostile page of "<<<<" or unclosed tags cannot stall the tab.
// Scripts, styles and comments go first, in dropRawText.
const DROPPED_BLOCKS = ["noscript", "svg", "template", "head", "nav", "footer", "iframe", "canvas", "select"];
const BLOCK_TAGS =
  "p|div|section|article|main|header|aside|form|table|thead|tbody|tfoot|tr|ul|ol|dl|dd|dt|pre|blockquote|figure|figcaption|address|details|summary|hr";

const NAMED_ENTITIES: Record<string, string> = {
  amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " ", ndash: "–", mdash: "—", hellip: "…",
  lsquo: "‘", rsquo: "’", ldquo: "“", rdquo: "”", laquo: "«", raquo: "»", copy: "©", reg: "®",
  trade: "™", middot: "·", bull: "•", deg: "°", times: "×", euro: "€", pound: "£", shy: "",
};

/** Decodes numeric entities and the common named ones; unknown names stay as they are. */
export function decodeEntities(text: string): string {
  return text.replace(/&(#x[0-9a-f]{1,6}|#\d{1,7}|[a-z]{2,8});/gi, (whole, body: string) => {
    if (body[0] === "#") {
      const code = body[1] === "x" || body[1] === "X" ? Number.parseInt(body.slice(2), 16) : Number(body.slice(1));
      return code > 0 && code <= 0x10ffff && (code < 0xd800 || code > 0xdfff) ? String.fromCodePoint(code) : whole;
    }
    return NAMED_ENTITIES[body.toLowerCase()] ?? whole;
  });
}

/** Removes tags and decodes entities: for short HTML such as search snippets. */
export function stripTags(html: string): string {
  return decodeEntities(html.replace(/<[^<>]*>/g, "")).replace(/\s+/g, " ").trim();
}

/** Where a tag's name ends, as HTML ends it: "<svg-icon>" and "<style-guide>" are other elements. */
const NAME_END = "(?=[\\s/>]|$)";

/**
 * Drops comments, scripts and styles in one pass from the left, so that whichever starts first wins:
 * a "<!--" inside a script is the script's text, and a "<script" inside a comment is the comment's.
 * A comment with no end runs to the end of the page; a script or style with no closer loses only its
 * opener. Each closer is looked for from where the last one ended, so the time stays linear. A
 * comment leaves nothing in its place (React puts "<!-- -->" between parts of one word or number).
 */
function dropRawText(html: string): string {
  const start = new RegExp(`<!--|<(script|style)${NAME_END}[^<>]*>?`, "gi");
  const more = { comment: true, script: true, style: true };
  let out = "";
  let from = 0;
  for (let m = start.exec(html); m; m = start.exec(html)) {
    const tag = m[1]?.toLowerCase() as "script" | "style" | undefined;
    out += `${html.slice(from, m.index)}${tag ? " " : ""}`;
    from = m.index + m[0].length;
    const kind = tag ?? "comment";
    const closer = tag ? new RegExp(`</${tag}\\s*>`, "gi") : /-->/g;
    let found: RegExpExecArray | null = null;
    // "<!-->" and "<!--->" are whole, empty comments.
    const empty = !tag && /^-?>/.exec(html.slice(from, from + 2));
    if (empty) {
      from += empty[0].length;
    } else if (more[kind]) {
      closer.lastIndex = from;
      found = closer.exec(html);
      if (!found) more[kind] = false; // none later either: stop looking
    }
    if (found) from = found.index + found[0].length;
    else if (kind === "comment" && !empty) from = html.length;
    start.lastIndex = from;
  }
  return out + html.slice(from);
}

/** Drops each `<tag …>…</tag>` block. An opener with no closer after it loses only itself. */
function dropBlocks(html: string, tag: string): string {
  const open = new RegExp(`<${tag}${NAME_END}[^<>]*>?`, "gi");
  const close = new RegExp(`</${tag}\\s*>`, "gi");
  let out = "";
  let from = 0;
  let closers = true;
  for (let m = open.exec(html); m; m = open.exec(html)) {
    out += `${html.slice(from, m.index)} `;
    from = m.index + m[0].length;
    if (closers) {
      close.lastIndex = from;
      const c = close.exec(html);
      if (c) from = c.index + c[0].length;
      else closers = false; // none later either: stop looking
    }
    open.lastIndex = from;
  }
  return out + html.slice(from);
}

/**
 * Turns an HTML page into plain text with Markdown-style headings and list items, the same in a
 * browser and in Node. Scripts, styles, navigation and footers are dropped.
 */
export function htmlToText(html: string): { title?: string; text: string } {
  const titleMatch = /<title\b[^<>]*>([^<]*)/i.exec(html);
  const title = titleMatch ? stripTags(titleMatch[1] ?? "") : "";

  let s = dropRawText(html);
  for (const tag of DROPPED_BLOCKS) s = dropBlocks(s, tag);
  s = s
    .replace(/<h([1-6])\b[^<>]*>/gi, (_, level: string) => `\n\n${"#".repeat(Number(level))} `)
    .replace(/<\/h[1-6]\s*>/gi, "\n\n")
    .replace(/<li\b[^<>]*>/gi, "\n- ")
    .replace(/<br\b[^<>]*>/gi, "\n")
    .replace(/<t[dh]\b[^<>]*>/gi, " | ")
    .replace(new RegExp(`</?(?:${BLOCK_TAGS})\\b[^<>]*>`, "gi"), "\n\n")
    .replace(/<[^<>]*>/g, "");
  s = decodeEntities(s);

  const lines = s.split(/\r?\n/).map((line) => line.replace(/[ \t\f\v ]+/g, " ").trim());
  const text = lines.join("\n").replace(/\n{3,}/g, "\n\n").trim();
  return title ? { title, text } : { text };
}
