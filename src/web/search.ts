import { stripTags } from "./html.js";
import type { SearchProvider, SearchResult } from "./plugin.js";

function base(fetchImpl: typeof fetch | undefined): typeof fetch {
  return (input, init) => (fetchImpl ?? fetch)(input, init);
}

async function json<T>(response: Response, service: string): Promise<T> {
  if (!response.ok) {
    response.body?.cancel().catch(() => {});
    throw new Error(`${service} answered HTTP ${response.status}${response.status === 429 ? " (rate limited)" : ""}`);
  }
  return (await response.json()) as T;
}

function keyOf(apiKey: string, service: string): string {
  const key = apiKey?.trim();
  if (!key) throw new Error(`${service} needs an API key.`);
  return key;
}

/**
 * Search with no key: English Wikipedia, GitHub repositories and Hacker News (Algolia), all open to
 * cross-origin reads. Results are taken in turn from each source, in that order. A source that fails
 * is left out; if all fail, the first error is thrown.
 */
export function keylessSearch(options: { fetchImpl?: typeof fetch } = {}): SearchProvider {
  const get = base(options.fetchImpl);

  const wikipedia = async (query: string, limit: number, signal?: AbortSignal): Promise<SearchResult[]> => {
    const url = `https://en.wikipedia.org/w/rest.php/v1/search/page?q=${encodeURIComponent(query)}&limit=${limit}`;
    const data = await json<{ pages?: Array<{ key?: string; title?: string; excerpt?: string; description?: string }> }>(
      await get(url, { signal: signal ?? null, credentials: "omit", headers: { "api-user-agent": "keyhole-harness" } }),
      "Wikipedia",
    );
    return (data.pages ?? []).filter((p) => p.key && p.title).map((p) => ({
      title: p.title!,
      url: `https://en.wikipedia.org/wiki/${encodeURIComponent(p.key!.replace(/ /g, "_"))}`,
      snippet: [p.description, p.excerpt ? stripTags(p.excerpt) : ""].filter(Boolean).join(": "),
    }));
  };

  const hackerNews = async (query: string, limit: number, signal?: AbortSignal): Promise<SearchResult[]> => {
    const url = `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(query)}&tags=story&hitsPerPage=${limit}`;
    const data = await json<{ hits?: Array<{ objectID?: string; title?: string; url?: string; points?: number; num_comments?: number; created_at?: string }> }>(
      await get(url, { signal: signal ?? null, credentials: "omit" }),
      "Hacker News",
    );
    return (data.hits ?? []).filter((h) => h.title && h.objectID).map((h) => ({
      title: h.title!,
      url: h.url || `https://news.ycombinator.com/item?id=${h.objectID}`,
      snippet: `Hacker News story, ${h.points ?? 0} points, ${h.num_comments ?? 0} comments${h.created_at ? `, ${h.created_at.slice(0, 10)}` : ""}.`,
    }));
  };

  const github = async (query: string, limit: number, signal?: AbortSignal): Promise<SearchResult[]> => {
    const url = `https://api.github.com/search/repositories?q=${encodeURIComponent(query)}&per_page=${limit}`;
    const data = await json<{ items?: Array<{ full_name?: string; html_url?: string; description?: string | null; stargazers_count?: number }> }>(
      await get(url, { signal: signal ?? null, credentials: "omit" }),
      "GitHub",
    );
    return (data.items ?? []).filter((r) => r.full_name && r.html_url).map((r) => ({
      title: r.full_name!,
      url: r.html_url!,
      snippet: `GitHub repository${typeof r.stargazers_count === "number" ? `, ${r.stargazers_count} stars` : ""}${r.description ? `: ${r.description}` : ""}`,
    }));
  };

  return {
    async search(query, { signal, limit }) {
      const settled = await Promise.allSettled([wikipedia, github, hackerNews].map((source) => source(query, limit, signal)));
      signal?.throwIfAborted();
      const lists = settled.flatMap((s) => (s.status === "fulfilled" ? [s.value] : []));
      if (lists.length === 0) throw (settled[0] as PromiseRejectedResult).reason;
      const merged: SearchResult[] = [];
      for (let i = 0; merged.length < limit && lists.some((list) => i < list.length); i++) {
        for (const list of lists) if (i < list.length && merged.length < limit) merged.push(list[i]!);
      }
      return merged;
    },
  };
}

/** Tavily search with the user's own key (sent from the browser; Tavily allows cross-origin calls). */
export function tavilySearch(options: { apiKey: string; fetchImpl?: typeof fetch }): SearchProvider {
  const get = base(options.fetchImpl);
  return {
    async search(query, { signal, limit }) {
      const key = keyOf(options.apiKey, "Tavily");
      const data = await json<{ results?: Array<{ title?: string; url?: string; content?: string }> }>(
        await get("https://api.tavily.com/search", {
          method: "POST",
          signal: signal ?? null,
          credentials: "omit",
          redirect: "error", // the key goes to this host only
          headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
          body: JSON.stringify({ query, max_results: limit, search_depth: "basic" }),
        }),
        "Tavily",
      );
      return (data.results ?? []).filter((r) => r.url).map((r) => ({ title: r.title ?? r.url!, url: r.url!, snippet: r.content ?? "" }));
    },
  };
}

/** Exa search with the user's own key (sent from the browser; Exa allows cross-origin calls). */
export function exaSearch(options: { apiKey: string; fetchImpl?: typeof fetch }): SearchProvider {
  const get = base(options.fetchImpl);
  return {
    async search(query, { signal, limit }) {
      const key = keyOf(options.apiKey, "Exa");
      const data = await json<{ results?: Array<{ title?: string | null; url?: string; highlights?: string[] }> }>(
        await get("https://api.exa.ai/search", {
          method: "POST",
          signal: signal ?? null,
          credentials: "omit",
          redirect: "error", // the key goes to this host only
          headers: { "x-api-key": key, "content-type": "application/json" },
          body: JSON.stringify({ query, numResults: limit, contents: { highlights: true } }),
        }),
        "Exa",
      );
      return (data.results ?? []).filter((r) => r.url).map((r) => ({
        title: r.title || r.url!,
        url: r.url!,
        snippet: r.highlights?.[0] ?? "",
      }));
    },
  };
}
