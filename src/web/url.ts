const PRIVATE_V4: Array<[number, number]> = [
  // [network, prefix length]
  [0x00000000, 8], // 0.0.0.0/8 "this network"
  [0x0a000000, 8], // 10/8
  [0x64400000, 10], // 100.64/10 carrier-grade NAT
  [0x7f000000, 8], // 127/8 loopback
  [0xa9fe0000, 16], // 169.254/16 link-local
  [0xac100000, 12], // 172.16/12
  [0xc0000000, 24], // 192.0.0/24
  [0xc0a80000, 16], // 192.168/16
  [0xc6120000, 15], // 198.18/15 benchmarking
  [0xe0000000, 4], // 224/4 multicast
  [0xf0000000, 4], // 240/4 reserved, broadcast
];

function v4Number(host: string): number | undefined {
  const parts = host.split(".");
  if (parts.length !== 4) return undefined;
  let value = 0;
  for (const part of parts) {
    if (!/^\d{1,3}$/.test(part)) return undefined;
    const n = Number(part);
    if (n > 255) return undefined;
    value = value * 256 + n;
  }
  return value;
}

function privateV4(value: number): boolean {
  return PRIVATE_V4.some(([network, bits]) => Math.floor(value / 2 ** (32 - bits)) === Math.floor(network / 2 ** (32 - bits)));
}

/** Expands an IPv6 address (no brackets, no zone) into eight 16-bit groups. */
function v6Groups(host: string): number[] | undefined {
  let text = host.toLowerCase();
  const tail: number[] = [];
  const dotted = /^(.*:)(\d+\.\d+\.\d+\.\d+)$/.exec(text);
  if (dotted) {
    const v4 = v4Number(dotted[2]!);
    if (v4 === undefined) return undefined;
    tail.push(Math.floor(v4 / 65536), v4 % 65536);
    text = dotted[1]!.endsWith("::") ? dotted[1]! : dotted[1]!.slice(0, -1);
  }
  const halves = text.split("::");
  if (halves.length > 2) return undefined;
  const parse = (part: string): number[] | undefined => {
    if (part === "") return [];
    const groups = part.split(":").map((g) => (/^[0-9a-f]{1,4}$/.test(g) ? Number.parseInt(g, 16) : Number.NaN));
    return groups.some(Number.isNaN) ? undefined : groups;
  };
  const head = parse(halves[0]!);
  const rest = halves.length === 2 ? parse(halves[1]!) : [];
  if (!head || !rest) return undefined;
  const known = head.length + rest.length + tail.length;
  if (halves.length === 1 && known !== 8) return undefined;
  if (known > 8) return undefined;
  return [...head, ...new Array<number>(8 - known).fill(0), ...rest, ...tail];
}

/**
 * True for a host name or IP address that points into a private, loopback, link-local or other
 * non-public network: `localhost`, `*.localhost`, `*.local`, `*.internal`, and the matching IPv4
 * and IPv6 ranges (IPv4-mapped IPv6 included). Takes a URL's `hostname` (IPv6 may keep brackets).
 */
export function isPrivateHost(hostname: string): boolean {
  const host = hostname.toLowerCase().replace(/^\[|\]$/g, "").replace(/\.$/, "");
  if (host === "" || host === "localhost" || /\.(?:localhost|local|internal)$/.test(host)) return true;
  const v4 = v4Number(host);
  if (v4 !== undefined) return privateV4(v4);
  if (!host.includes(":")) return false;
  const groups = v6Groups(host.replace(/%.*$/, ""));
  if (!groups) return true; // an address we cannot read is not trusted
  const [a = 0] = groups;
  if (groups.every((g) => g === 0)) return true; // ::
  if (groups.slice(0, 7).every((g) => g === 0) && groups[7] === 1) return true; // ::1
  if ((a & 0xfe00) === 0xfc00) return true; // fc00::/7 unique local
  if ((a & 0xffc0) === 0xfe80) return true; // fe80::/10 link-local
  if ((a & 0xff00) === 0xff00) return true; // ff00::/8 multicast
  const embedded = groups[6]! * 65536 + groups[7]!;
  // IPv4-mapped and IPv4-compatible (::ffff:a.b.c.d, ::a.b.c.d), and NAT64 (64:ff9b::a.b.c.d).
  const mapped = groups.slice(0, 5).every((g) => g === 0) && (groups[5] === 0xffff || groups[5] === 0);
  const nat64 = a === 0x64 && groups[1] === 0xff9b && groups.slice(2, 6).every((g) => g === 0);
  if (mapped || nat64) return privateV4(embedded);
  if (a === 0x64 && groups[1] === 0xff9b && groups[2] === 1) return true; // 64:ff9b:1::/48, local NAT64
  return false;
}

/** Checks a URL a model asked for: http or https, no user name or password, a public host. */
export function checkUrl(input: unknown): { url: URL } | { error: string } {
  if (typeof input !== "string" || !input.trim()) return { error: "url is required." };
  const text = input.trim();
  if (text.length > 2048) return { error: "The URL is longer than 2,048 characters." };
  let url: URL;
  try {
    url = new URL(text);
  } catch {
    return { error: `Not a valid URL: ${JSON.stringify(text.slice(0, 200))}. Give a full http(s) URL.` };
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return { error: "Only http and https URLs can be fetched." };
  if (url.username || url.password) return { error: "URLs with a user name or password are not fetched." };
  if (isPrivateHost(url.hostname)) return { error: "Private and local network addresses are not fetched." };
  return { url };
}
