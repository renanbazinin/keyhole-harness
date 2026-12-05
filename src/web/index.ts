// keyhole-harness/web: web_search and web_fetch as a plugin, with fetchers and search providers that
// work from a web page (no server of our own) and on a server. Everything that reaches the network
// is passed in (fetchImpl, searchProvider, lookup); nothing here imports from Node.
export { web, UNTRUSTED_RULE } from "./plugin.js";
export type { SearchProvider, SearchResult, UrlApproval, WebOptions } from "./plugin.js";
export { directFetch, jinaReader, publicFetch } from "./fetchers.js";
export type { LookupAll } from "./fetchers.js";
export { keylessSearch, tavilySearch, exaSearch } from "./search.js";
