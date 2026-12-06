import { decodeEntities, stripTags } from "./html.js";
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

export const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAY_MS = 86_400_000;

/** A question for news rather than about a subject: "latest news", "headlines", "what happened today" (not "Hacker News"). */
const NEWS_QUESTION =
  /(?<![\p{L}\p{N}])(?<!hacker\s)(?:news|headlines?|current events?)(?![\p{L}\p{N}])|(?<![\p{L}\p{N}])happen(?:ed|ing)(?![\p{L}\p{N}])[^.?!]*(?<![\p{L}\p{N}])(?:today|yesterday|this week|now)(?![\p{L}\p{N}])/iu;

/** Words of a news question that name no subject. What is left is its topic. */
const NEWS_WORDS = new Set(
  ("news headline headlines current currently event events breaking latest lately recent recently newest today todays yesterday " +
    "this week now right last past few days hours top world global what whats is are was were the an about on in of for from " +
    "any me tell give show please happened happening going there new update updates story stories and or with to").split(" "),
);
const MONTH_WORDS = new Set(MONTHS.map((month) => month.toLowerCase()));

/** Whether a question asks for news ("latest news", "headlines", "what happened today"). */
export const isNewsQuestion = (text: string) => NEWS_QUESTION.test(text);

/** The subject of a news question, as lower-case words ([] for plain "latest news"); dates are not a subject. */
export function newsTopic(query: string): string[] {
  return query
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .filter((word) => word.length > 1 && !NEWS_WORDS.has(word) && !MONTH_WORDS.has(word) && !/^\d+$/.test(word));
}

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** How many topic words a text holds: whole words up to 3 letters ("AI"), word starts beyond ("Gambia" in "Gambian"). */
function topicScore(text: string, topic: string[]): number {
  return topic.filter((word) =>
    new RegExp(`(?<![\\p{L}\\p{N}])${escapeRegExp(word)}${word.length <= 3 ? "(?![\\p{L}\\p{N}])" : ""}`, "iu").test(text),
  ).length;
}

const dayName = (date: Date) => `${date.getUTCDate()} ${MONTHS[date.getUTCMonth()]} ${date.getUTCFullYear()}`;
const wikiUrl = (title: string) => `https://en.wikipedia.org/wiki/${encodeURIComponent(title.trim().replace(/ /g, "_"))}`;
/** The target of the first [[link]] in wikitext. */
const firstLink = (wikitext: string) => /\[\[([^|\]#]+)/.exec(wikitext)?.[1]?.trim();

/** Wikitext as plain text, and the name of its first cited source ("[https://… (BBC News)]"). */
function plainWikitext(wikitext: string): { text: string; source: string } {
  let source = "";
  const text = wikitext
    .replace(/<ref[^>]*\/>|<ref[^>]*>[\s\S]*?<\/ref>/gi, "")
    .replace(/\{\{[^{}]*\}\}/g, "")
    .replace(/\[(?:https?:)?\/\/[^\s\]]+(?:\s+([^\]]*))?\]/g, (_, label: string | undefined) => {
      source ||= (label ?? "").replace(/'{2,}/g, "").replace(/^\(|\)$/g, "").trim();
      return "";
    })
    .replace(/\[\[(?:[^|\]]*\|)?([^\]]*)\]\]/g, "$1")
    .replace(/'{2,}/g, "");
  return { text: decodeEntities(text).replace(/\s+/g, " ").replace(/\s+([.,;:])/g, "$1").trim(), source };
}

type NewsItem = SearchResult & { score: number };

/**
 * The events of one daily page of Wikipedia's Current events portal. Each one is a bullet with no
 * deeper bullet under it; the bullets above it name its topic, which is the result's page.
 */
function currentEventItems(wikitext: string, day: string, topic: string[]): NewsItem[] {
  const items: NewsItem[] = [];
  const lines = wikitext.replace(/<!--[\s\S]*?-->/g, "").split("\n");
  const bullets: Array<{ depth: number; text: string; category: string }> = [];
  let category = "";
  for (const line of lines) {
    const heading = /^'''([^']+)'''\s*$/.exec(line.trim());
    if (heading) category = heading[1]!.trim();
    const bullet = /^(\*+)\s*(.*)$/.exec(line);
    if (bullet) bullets.push({ depth: bullet[1]!.length, text: bullet[2]!.trim(), category });
  }
  const chain: string[] = [];
  bullets.forEach((bullet, index) => {
    chain.length = bullet.depth - 1;
    chain[bullet.depth - 1] = bullet.text;
    const next = bullets[index + 1];
    if (!bullet.text || (next && next.depth > bullet.depth)) return;
    const parents = chain.slice(0, bullet.depth - 1).filter(Boolean);
    // The heading counts too, so that "sports news" or "science news" finds its section; the cited
    // sources do not ("France" is not in every item that cites France 24).
    const cited = /\[(?:https?:)?\/\/[^\]]*\]/g;
    const score = topic.length > 0 ? topicScore([bullet.category, ...parents, bullet.text].join(" ").replace(cited, ""), topic) : 0;
    if (topic.length > 0 && score === 0) return;
    const event = plainWikitext(bullet.text);
    if (!event.text) return;
    const parent = parents.at(-1);
    const page = (parent && firstLink(parent)) || firstLink(bullet.text);
    items.push({
      title: parent ? plainWikitext(parent).text : bullet.category || `Current events, ${day}`,
      url: page ? wikiUrl(page) : wikiUrl(`Portal:Current events/${day.split(" ").reverse().join(" ")}`),
      snippet: `${day}: ${event.text}${event.source ? ` (${event.source})` : ""}`,
      score,
    });
  });
  return items;
}

/**
 * Search with no key, from sources open to cross-origin reads. A question about a subject searches
 * English Wikipedia, GitHub repositories and Hacker News (Algolia), taking results in turn from each.
 * A question for news ("latest news", "news about X", "headlines") reads Wikipedia's "In the news"
 * and its Current events of the last 7 days instead, with Hacker News stories of the last 7 days
 * (tech news) and, for a topic, Wikipedia articles after them. A source that fails is left out; if
 * all fail, the first error is thrown. `now` gives the date (UTC) for the news.
 */
export function keylessSearch(options: { fetchImpl?: typeof fetch; now?: () => Date } = {}): SearchProvider {
  const get = base(options.fetchImpl);
  const now = options.now ?? (() => new Date());
  const wikimedia = (url: string, signal?: AbortSignal) =>
    get(url, { signal: signal ?? null, credentials: "omit", headers: { "api-user-agent": "keyhole-harness" } });

  const wikipedia = async (query: string, limit: number, signal?: AbortSignal): Promise<SearchResult[]> => {
    const url = `https://en.wikipedia.org/w/rest.php/v1/search/page?q=${encodeURIComponent(query)}&limit=${limit}`;
    const data = await json<{ pages?: Array<{ key?: string; title?: string; excerpt?: string; description?: string }> }>(
      await wikimedia(url, signal),
      "Wikipedia",
    );
    return (data.pages ?? []).filter((p) => p.key && p.title).map((p) => ({
      title: p.title!,
      url: wikiUrl(p.key!),
      snippet: [p.description, p.excerpt ? stripTags(p.excerpt) : ""].filter(Boolean).join(": "),
    }));
  };

  type Hit = { objectID?: string; title?: string; url?: string; points?: number; num_comments?: number; created_at?: string };
  const hackerNewsAt = async (url: string, label: string, signal?: AbortSignal): Promise<SearchResult[]> => {
    const data = await json<{ hits?: Hit[] }>(await get(url, { signal: signal ?? null, credentials: "omit" }), "Hacker News");
    return (data.hits ?? []).filter((h) => h.title && h.objectID).map((h) => ({
      title: h.title!,
      url: h.url || `https://news.ycombinator.com/item?id=${h.objectID}`,
      snippet: `${label}, ${h.points ?? 0} points, ${h.num_comments ?? 0} comments${h.created_at ? `, ${h.created_at.slice(0, 10)}` : ""}.`,
    }));
  };

  const hackerNews = (query: string, limit: number, signal?: AbortSignal) =>
    hackerNewsAt(`https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(query)}&tags=story&hitsPerPage=${limit}`, "Hacker News story", signal);

  /** The front page, or for a topic its stories of the last 7 days with 10 points or more. */
  const hackerNewsRecent = (topic: string[], limit: number, signal?: AbortSignal) => {
    const since = Math.floor((now().getTime() - 7 * DAY_MS) / 1000);
    const url =
      topic.length === 0
        ? `https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=${limit}`
        : `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(topic.join(" "))}&tags=story` +
          `&numericFilters=${encodeURIComponent(`created_at_i>${since},points>=10`)}&typoTolerance=false&hitsPerPage=${limit}`;
    return hackerNewsAt(url, "Hacker News story (tech news)", signal);
  };

  /** Wikipedia's "In the news": its few top stories of the moment, in today's (UTC) feed only. */
  const inTheNews = async (signal?: AbortSignal): Promise<SearchResult[]> => {
    const today = now();
    const path = today.toISOString().slice(0, 10).replace(/-/g, "/");
    type Link = { title?: string; normalizedtitle?: string; content_urls?: { desktop?: { page?: string } } };
    const data = await json<{ news?: Array<{ story?: string; links?: Link[] }> }>(
      await wikimedia(`https://en.wikipedia.org/api/rest_v1/feed/featured/${path}`, signal),
      "Wikipedia",
    );
    return (data.news ?? []).flatMap((item) => {
      // The story's own article is its bold link; the links come in the order of the text.
      const bold = /<b\b[^>]*>\s*<a\b[^>]*?href="\.\/([^"#?]+)/.exec(item.story ?? "")?.[1];
      const named = (link: Link) => bold !== undefined && link.title === decodeURIComponent(bold);
      const link = item.links?.find(named) ?? item.links?.[0];
      const url = link?.content_urls?.desktop?.page;
      const story = stripTags(item.story ?? "");
      if (!link || !url || !story) return [];
      // Each story starts with the day it was posted: "<!--Dec 04-->".
      const posted = /<!--\s*([A-Z][a-z]{2})\w*\s+(\d{1,2})\s*-->/.exec(item.story ?? "");
      const month = posted ? MONTHS.findIndex((m) => m.startsWith(posted[1]!)) : -1;
      const year = today.getUTCFullYear() - (month > today.getUTCMonth() ? 1 : 0);
      const day = month >= 0 ? `${Number(posted![2])} ${MONTHS[month]} ${year}` : "";
      return [{ title: link.normalizedtitle ?? (link.title ?? "").replace(/_/g, " "), url, snippet: `In the news${day ? `, ${day}` : ""}: ${story}` }];
    });
  };

  /** Wikipedia's Current events of the last 7 days (UTC), newest first; for a topic, the best matches first. */
  const currentEvents = async (topic: string[], signal?: AbortSignal): Promise<SearchResult[]> => {
    const today = now();
    const days = Array.from({ length: 7 }, (_, i) => new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate() - i)));
    const params = new URLSearchParams({
      action: "query",
      prop: "revisions",
      rvprop: "content",
      rvslots: "main",
      titles: days.map((d) => `Portal:Current events/${d.getUTCFullYear()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`).join("|"),
      format: "json",
      formatversion: "2",
      origin: "*",
    });
    type Page = { title?: string; revisions?: Array<{ slots?: { main?: { content?: string } } }> };
    const data = await json<{ query?: { pages?: Page[] } }>(await wikimedia(`https://en.wikipedia.org/w/api.php?${params}`, signal), "Wikipedia");
    const byTitle = new Map((data.query?.pages ?? []).map((p) => [p.title ?? "", p.revisions?.[0]?.slots?.main?.content ?? ""]));
    const items = days.flatMap((d) =>
      currentEventItems(byTitle.get(`Portal:Current events/${d.getUTCFullYear()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`) ?? "", dayName(d), topic),
    );
    // Only the events that hold the most topic words ("South Korea", not "Southern Syria"), newest day first.
    const best = Math.max(0, ...items.map((item) => item.score));
    return items.filter((item) => item.score === best).map(({ score: _, ...result }) => result);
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

  /** Results taken in turn from the first `inTurn` lists, then the rest after them, in order. */
  const merge = async (sources: Array<Promise<SearchResult[]>>, inTurn: number, limit: number, signal?: AbortSignal) => {
    const settled = await Promise.allSettled(sources);
    signal?.throwIfAborted();
    if (settled.every((s) => s.status === "rejected")) throw (settled[0] as PromiseRejectedResult).reason;
    const lists = settled.map((s) => (s.status === "fulfilled" ? s.value : []));
    const turns = lists.slice(0, inTurn);
    const merged: SearchResult[] = [];
    for (let i = 0; merged.length < limit && turns.some((list) => i < list.length); i++) {
      for (const list of turns) if (i < list.length && merged.length < limit) merged.push(list[i]!);
    }
    for (const list of lists.slice(inTurn)) merged.push(...list.slice(0, limit - merged.length));
    return merged;
  };

  return {
    async search(query, { signal, limit }) {
      if (!isNewsQuestion(query)) {
        return merge([wikipedia(query, limit, signal), github(query, limit, signal), hackerNews(query, limit, signal)], 3, limit, signal);
      }
      const topic = newsTopic(query);
      if (topic.length === 0) {
        return merge([inTheNews(signal), currentEvents(topic, signal), hackerNewsRecent(topic, limit, signal)], 2, limit, signal);
      }
      return merge(
        [currentEvents(topic, signal), hackerNewsRecent(topic, limit, signal), wikipedia(topic.join(" "), limit, signal)],
        1,
        limit,
        signal,
      );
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
