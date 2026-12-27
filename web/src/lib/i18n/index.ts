import {
  CATALOG,
  DEFAULT_LANGUAGE,
  LANGUAGE_ALIASES,
  LANGUAGE_TAGS,
  SUPPORTED_LANGUAGES,
  WORKER_LANGUAGE_CHOICES,
  type LanguageCode,
  type TranslationKey,
} from "./catalog";

export {
  CATALOG,
  DEFAULT_LANGUAGE,
  LANGUAGE_ALIASES,
  LANGUAGE_TAGS,
  SUPPORTED_LANGUAGES,
  WORKER_LANGUAGE_CHOICES,
};
export type { LanguageCode, TranslationKey };

export function normalizeLanguage(lang?: string | null): LanguageCode {
  if (!lang || !lang.trim()) return DEFAULT_LANGUAGE;
  const key = lang.trim().toLowerCase().replace(/[-\s]+/g, "_");
  return LANGUAGE_ALIASES[key] ?? DEFAULT_LANGUAGE;
}

export function t(
  key: TranslationKey | string,
  lang: string = DEFAULT_LANGUAGE,
  params?: Record<string, string | number>,
): string {
  const code = normalizeLanguage(lang);
  const table = CATALOG[code] as Record<string, string>;
  const enTable = CATALOG.en as Record<string, string>;
  let template = table[key] ?? enTable[key] ?? key;
  if (params) {
    template = template.replace(/\{(\w+)\}/g, (match, name: string) =>
      name in params ? String(params[name]) : match,
    );
  }
  return template;
}

export function allTranslationKeys(): TranslationKey[] {
  return Object.keys(CATALOG.en) as TranslationKey[];
}
