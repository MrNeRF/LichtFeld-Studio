# SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Localized count helpers and the central extension point for grammar rules.

Locale JSON files keep their text declarative as ``<base>.one``, ``<base>.few``,
and ``<base>.other``. This module selects the form needed by the active language.
Polish currently uses its three shipped forms; other shipped languages use the
``one``/``other`` subset. Add future language-specific grammar here and cover its
boundary values in ``test_localization_contracts.py`` before using it in UI code.
"""

import re

# Shipped languages that write 0,5 for one half.
DECIMAL_COMMA_LANGUAGES = frozenset({"de", "es", "fr", "it", "nl", "pl", "tr"})

_COMMA_GROUPS_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+")
_DOT_GROUPS_RE = re.compile(r"[+-]?\d{1,3}(?:\.\d{3})+")


def uses_decimal_comma() -> bool:
    """Whether the active UI language writes a comma as the decimal separator."""
    try:
        import lichtfeld as lf

        return lf.ui.get_current_language() in DECIMAL_COMMA_LANGUAGES
    except (ImportError, AttributeError):
        return False


def normalize_decimal_text(value: object) -> str:
    """Return typed decimal text with a dot separator, 0,5 as 0.5 where the UI language writes it so.

    Text with a dot or several commas is returned unchanged for the caller's own rules.
    """
    text = str(value).strip()
    if text.count(",") == 1 and "." not in text and uses_decimal_comma():
        return text.replace(",", ".")
    return text


def normalize_integer_text(value: object) -> str:
    """Return typed whole-number text without digit groups.

    30,000 is how the app shows counts in every language; 30.000 is a group only where
    the comma is the decimal separator. Any other text is returned unchanged.
    """
    text = str(value).strip()
    if _COMMA_GROUPS_RE.fullmatch(text):
        return text.replace(",", "")
    if _DOT_GROUPS_RE.fullmatch(text) and uses_decimal_comma():
        return text.replace(".", "")
    return text


def search_key(value: object) -> str:
    """Fold text for searching, so that i, I, \u0130 and \u0131 all match each other.

    str.casefold() turns \u0130 into i plus a combining dot and keeps \u0131. Not for paths or ids.
    """
    return str(value or "").casefold().replace("i\u0307", "i").replace("\u0131", "i")


def plural_form(language: str, count: int) -> str:
    """Return the plural form supported by the shipped locale catalogs."""
    if language == "pl":
        absolute_count = abs(count)
        if absolute_count == 1:
            return "one"
        if 2 <= absolute_count % 10 <= 4 and not 12 <= absolute_count % 100 <= 14:
            return "few"
        return "other"
    return "one" if abs(count) == 1 else "other"


def localized_count(
    key: str,
    count: int,
    *,
    plural_count: int | None = None,
    **values: object,
) -> str:
    """Format a count-sensitive localization key using the active language."""
    import lichtfeld as lf

    form = plural_form(
        lf.ui.get_current_language(), count if plural_count is None else plural_count
    )
    return safe_format(lf.ui.tr(f"{key}.{form}"), count=count, **values)


def _grouped(value: object) -> object:
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else value


def safe_format(text: str, *args: object, **values: object) -> str:
    """Format translator-controlled text without allowing malformed braces to escape.

    Integers are shown with digit groups, 1234 as 1,234.
    """
    try:
        return text.format(*(_grouped(arg) for arg in args), **{key: _grouped(value) for key, value in values.items()})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return text
