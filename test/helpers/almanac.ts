/**
 * A made-up almanac page for the web eval: deterministic HTML that comes to about 28,000 tokens of
 * text by the harness's estimate, with one fact to find (the year the Varrow Point lighthouse was
 * first lit) and a few lighthouses with other years around it.
 */
export const ALMANAC_URL = "https://almanac.example.org/veldmar";
export const ALMANAC_QUESTION =
  `Read the web page ${ALMANAC_URL} and tell me: in which year was the lighthouse at Varrow Point first lit?`;
export const ALMANAC_ANSWER = "1847";

const SYLLABLES = ["os", "trel", "var", "dun", "mel", "ka", "rin", "tor", "bel", "sa", "ven", "lo", "mar", "ith", "gal", "ner", "pa", "cor", "fen", "dra"];
const RIVERS = ["Tamsen", "Orve", "Lissa", "Brenn", "Kald", "Merrow", "Sutt", "Avel"];
const GOODS = ["copper bells", "salted herring", "wool cloth", "rope", "barley beer", "glass beads", "oak barrels", "smoked eel", "linen", "slate tiles"];
const DAYS = ["Mondays", "Tuesdays", "Wednesdays", "Thursdays", "Fridays", "Saturdays"];
const TRADES = ["fishers", "weavers", "coopers", "smiths", "potters", "boatwrights", "salt makers", "millers"];

function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function almanacHtml(sections = 186): string {
  const next = random(20261205);
  const pick = <T>(list: readonly T[]): T => list[Math.floor(next() * list.length)]!;
  const between = (low: number, high: number) => low + Math.floor(next() * (high - low + 1));
  const two = <T>(list: readonly T[]): [T, T] => {
    const first = pick(list);
    let second = pick(list);
    while (second === first) second = pick(list);
    return [first, second];
  };
  const name = () => {
    const word = Array.from({ length: between(2, 3) }, () => pick(SYLLABLES)).join("");
    return word[0]!.toUpperCase() + word.slice(1);
  };

  const lighthouses = new Map<number, string>([
    [Math.floor(sections * 0.22), "The lighthouse at Gull Head was first lit in 1803 and rebuilt in stone in 1851."],
    [Math.floor(sections * 0.47), "The lighthouse at Corran Spit was first lit in 1829 by the harbor board."],
    [Math.floor(sections * 0.71), "The lighthouse at Varrow Point was first lit in 1847 by keeper Ansel Dray, after two winters of wrecks on the outer shoals."],
    [Math.floor(sections * 0.88), "The lighthouse at Brenn Rock was first lit in 1866 and still carries its first lens."],
  ]);

  const out: string[] = [
    "<!doctype html>",
    '<html lang="en"><head><meta charset="utf-8"><title>The Coastal Almanac of Veldmar</title>',
    "<style>body{font-family:serif}</style><script>window.analytics=1</script></head><body>",
    '<nav><a href="/">Home</a> <a href="/index">Index</a></nav>',
    "<main><h1>The Coastal Almanac of Veldmar</h1>",
    "<p>A gazetteer of the towns, harbors and villages of the Veldmar coast, with their rivers, markets, trades and landmarks, as recorded by the survey of 1902.</p>",
  ];
  for (let i = 0; i < sections; i++) {
    const town = name();
    const river = pick(RIVERS);
    out.push(`<h2>${town}</h2>`);
    out.push(
      `<p>${town} lies on the River ${river}, ${between(3, 90)} km from the coast road. It was founded in ${between(1150, 1790)} and counted ${between(300, 24000).toLocaleString("en-US")} people in the census of 1901. The town is known for its ${two(GOODS).join(" and its ")}, and its market opens on ${pick(DAYS)}.</p>`,
    );
    out.push(
      `<p>Most families work as ${two(TRADES).join(" or ")}. The parish church of St. ${name()} dates from ${between(1200, 1850)}, and the bridge over the ${river} was rebuilt in ${between(1700, 1900)} after the floods.</p>`,
    );
    const landmark = lighthouses.get(i);
    out.push(
      `<ul><li>Harbor depth: ${between(2, 14)} m at low tide.</li><li>Nearest town: ${name()}, ${between(4, 40)} km.</li><li>${landmark ?? `Landmark: the ${pick(["old mill", "toll house", "watch tower", "market cross", "stone quay"])} of ${town}.`}</li></ul>`,
    );
  }
  out.push("</main><footer>© The Veldmar Survey. All rights reserved.</footer></body></html>");
  return out.join("\n");
}
