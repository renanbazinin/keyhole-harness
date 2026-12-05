const HEBREW_SCRIPT_RE = /[\u0590-\u05FF\uFB1D-\uFB4F]/;
const ARABIC_SCRIPT_RE = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC]/;
/** Letters of Persian, Urdu and other Arabic-script languages that Arabic itself does not use. */
const NON_ARABIC_ARABIC_SCRIPT_RE = /[\u067E\u0686\u0698\u06A9\u06AF\u06CC\u0679\u0688\u0691\u06BA\u06D2]/;
const CYRILLIC_RE = /[\u0400-\u04FF]/;
/** Cyrillic letters outside the Russian alphabet (Ukrainian і ї є ґ, Belarusian ў, Serbian ј љ њ, Kazakh ә қ …). */
const NON_RUSSIAN_CYRILLIC_RE = /[\u0400\u0402-\u040F\u0450\u0452-\u04FF]/;
const LATIN_LETTER_RE = /[A-Za-z]/;
/** Chinese, Japanese kana and Korean Hangul: such messages get no rule. */
const CJK_RE = /[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF]/;
/** Accented Latin letters (é, ñ, ü, ç, ł, ơ …): likely French, Spanish, German, Polish, Vietnamese … */
const ACCENTED_LATIN_RE = /[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF]/;

/** Explicit rule naming the language, in English plus its own name. */
function namedLanguageRule(english: string, native: string): string {
  return `LANGUAGE RULE: The user's latest message is in ${english} (${native}). Reply ONLY in natural ${english} (${native}) for this turn (ignore languages used in earlier turns). Never reply in Chinese and never repeat or echo the user's message. (Inside <think>, you may think briefly in English or ${english}.)`;
}

const GENERIC_LANGUAGE_RULE =
  "LANGUAGE RULE: Reply ONLY in the language of the user's latest message for this turn (ignore languages used in earlier turns). Never reply in Chinese and never repeat or echo the user's message.";

const ENGLISH_LANGUAGE_RULE =
  "LANGUAGE RULE: The user's latest message is in English. Reply ONLY in English for this turn (ignore languages used in earlier turns). Never reply in Chinese.";

/**
 * Generates an explicit system-level language lock from the latest user turn so small
 * multilingual weights (e.g. Qwen/Gemma) do not drift into Chinese or into an earlier turn's
 * language. Checked by script, first match wins:
 *
 * - Hebrew → explicit Hebrew rule.
 * - Arabic script → explicit Arabic rule; Persian/Urdu letters → generic "same language" rule.
 * - Cyrillic → explicit Russian rule; Ukrainian/Belarusian/Serbian/… letters → generic rule.
 * - Latin letters without Chinese/Japanese/Korean → English rule; accented letters
 *   (French, Spanish, Polish, …) → generic rule.
 * - Anything else (Chinese, Japanese, Korean, empty text) → "" (no rule).
 */
export function detectLanguageDirective(text: string): string {
  const sample = text.trim();
  if (!sample) return "";
  if (HEBREW_SCRIPT_RE.test(sample)) {
    return namedLanguageRule("Hebrew", "עברית");
  }
  if (ARABIC_SCRIPT_RE.test(sample)) {
    return NON_ARABIC_ARABIC_SCRIPT_RE.test(sample) ? GENERIC_LANGUAGE_RULE : namedLanguageRule("Arabic", "العربية");
  }
  if (CYRILLIC_RE.test(sample)) {
    return NON_RUSSIAN_CYRILLIC_RE.test(sample) ? GENERIC_LANGUAGE_RULE : namedLanguageRule("Russian", "русский");
  }
  if (LATIN_LETTER_RE.test(sample) && !CJK_RE.test(sample)) {
    return ACCENTED_LATIN_RE.test(sample) ? GENERIC_LANGUAGE_RULE : ENGLISH_LANGUAGE_RULE;
  }
  return "";
}
