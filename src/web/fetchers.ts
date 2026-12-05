import { isPrivateHost } from "./url.js";

/** A `fetch` to call: the one given, or the global one at call time. */
function base(fetchImpl: typeof fetch | undefined): typeof fetch {
  return (input, init) => (fetchImpl ?? fetch)(input, init);
}

const urlOf = (input: string | URL | Request) =>
  typeof input === "string" ? input : input instanceof URL ? input.href : input.url;

function textResponse(text: string): Response {
  return new Response(text, { status: 200, headers: { "content-type": "text/plain; charset=utf-8" } });
}

/** What `directFetch` says when the browser could not read a page. */
export const CROSS_ORIGIN_HINT =
  "the site did not answer, or it does not let a web page read it (cross-origin). Try another source.";

/**
 * A plain browser fetch, for sites that allow cross-origin reads: a CORS "simple" GET, no cookies,
 * `http:` raised to `https:` (an https page may not read http). Two kinds of URL that keyless search
 * returns are read through open APIs instead, because their pages do not allow cross-origin reads:
 * Wikipedia articles (the article's plain text) and GitHub repositories (the README).
 */
export function directFetch(options: { fetchImpl?: typeof fetch } = {}): typeof fetch {
  const get = base(options.fetchImpl);
  return async (input, init) => {
    const url = new URL(urlOf(input));
    if (url.protocol === "http:") url.protocol = "https:";
    const signal = init?.signal ?? null;

    const wiki = /^([a-z][a-z-]*)\.(?:m\.)?wikipedia\.org$/.exec(url.hostname);
    if (wiki && url.pathname.startsWith("/wiki/") && url.pathname.length > 6) {
      const title = decodeURIComponent(url.pathname.slice(6)).replace(/_/g, " ");
      const api = new URL(`https://${wiki[1]}.wikipedia.org/w/api.php`);
      api.search = new URLSearchParams({
        action: "query", prop: "extracts", explaintext: "1", redirects: "1", titles: title,
        format: "json", formatversion: "2", origin: "*",
      }).toString();
      const response = await get(api.href, { signal, credentials: "omit" });
      if (!response.ok) return response;
      const data = (await response.json()) as { query?: { pages?: Array<{ title?: string; extract?: string }> } };
      const page = data.query?.pages?.[0];
      if (!page?.extract) return new Response("", { status: 404, headers: { "content-type": "text/plain" } });
      // "== History ==" headings as Markdown, so that the page's card has an outline.
      const text = page.extract.replace(/^(={2,6}) *(.+?) *\1$/gm, (_, marks: string, heading: string) => `${"#".repeat(marks.length)} ${heading}`);
      return textResponse(`# ${page.title ?? title}\n\n${text}`);
    }

    const repo = /^\/([\w.-]+)\/([\w.-]+)\/?$/.exec(url.pathname);
    if ((url.hostname === "github.com" || url.hostname === "www.github.com") && repo) {
      const response = await get(`https://api.github.com/repos/${repo[1]}/${repo[2]}/readme`, {
        signal,
        credentials: "omit",
        headers: { accept: "application/vnd.github.raw+json" },
      });
      if (!response.ok) return response;
      // Streamed on, so that the tool's byte cap applies as it reads.
      return new Response(response.body, { status: 200, headers: { "content-type": "text/plain; charset=utf-8" } });
    }

    try {
      return await get(url.href, { method: "GET", signal, credentials: "omit", redirect: "follow" });
    } catch (error) {
      // A browser reports a page that does not allow cross-origin reads as a bare TypeError, the same
      // as a site that does not answer.
      if (error instanceof TypeError && !signal?.aborted) throw new Error(CROSS_ORIGIN_HINT);
      throw error;
    }
  };
}

/**
 * Reads pages through Jina Reader (`https://r.jina.ai/<url>`), which allows cross-origin reads and
 * returns the page as Markdown, without a key (about 20 pages a minute). Jina sees every URL read
 * this way.
 */
export function jinaReader(options: { fetchImpl?: typeof fetch } = {}): typeof fetch {
  const get = base(options.fetchImpl);
  return (input, init) =>
    get(`https://r.jina.ai/${urlOf(input)}`, {
      method: "GET",
      signal: init?.signal ?? null,
      credentials: "omit",
      headers: { "x-retain-images": "none", "x-retain-links": "text" },
    });
}

/** Resolves a host name to all its addresses, as `lookup(host, { all: true })` of `node:dns/promises`. */
export type LookupAll = (hostname: string, options: { all: true }) => Promise<Array<{ address: string }>>;

const REDIRECTS = new Set([301, 302, 303, 307, 308]);
const MAX_REDIRECTS = 5;

/**
 * A fetch that reaches public addresses only, for servers (on Node:
 * `publicFetch({ lookup })` with `lookup` from `node:dns/promises`). Before each request, and before
 * each redirect it follows (at most 5), the host is resolved and every address must be public. A call
 * made with `redirect: "error"` (the search providers, which send keys) follows none.
 * The check and fetch's own DNS lookup are separate, so a host that changes its answer between the
 * two (DNS rebinding) is not caught.
 */
export function publicFetch(options: { lookup: LookupAll; fetchImpl?: typeof fetch }): typeof fetch {
  const get = base(options.fetchImpl);
  const assertPublic = async (url: URL) => {
    if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error(`Refused: a ${url.protocol} URL.`);
    if (isPrivateHost(url.hostname)) throw new Error("Refused: a private or local network address.");
    const host = url.hostname.replace(/^\[|\]$/g, "");
    if (/^[\d.]+$/.test(host) || host.includes(":")) return; // an IP address, checked above
    const addresses = await options.lookup(host, { all: true });
    if (addresses.length === 0 || addresses.some((a) => isPrivateHost(a.address))) {
      throw new Error(`Refused: ${host} resolves to a private or local network address.`);
    }
  };

  return async (input, init) => {
    let url = new URL(urlOf(input));
    for (let hop = 0; ; hop++) {
      await assertPublic(url);
      const response = await get(url.href, { ...init, redirect: "manual" });
      const location = response.headers.get("location");
      if (!REDIRECTS.has(response.status) || !location) return response;
      response.body?.cancel().catch(() => {});
      if (init?.redirect === "error") throw new TypeError("Refused: a redirect, and the call allows none.");
      if (hop >= MAX_REDIRECTS) throw new Error(`Too many redirects (more than ${MAX_REDIRECTS}).`);
      url = new URL(location, url);
    }
  };
}
