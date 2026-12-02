#!/usr/bin/env python3
"""Keep catalog auditing strict for both direct and plural string units."""
import copy
import importlib.util
from pathlib import Path
import unittest

# Resolve the sibling explicitly so the audit tests also run with Python's -I flag.
spec = importlib.util.spec_from_file_location("localization", Path(__file__).with_name("localization.py"))
localization = importlib.util.module_from_spec(spec)
spec.loader.exec_module(localization)

class LocalizationAudit(unittest.TestCase):
    def test_plural_branches_are_all_checked(self):
        entry = {'localizations': {'ru': {'variations': {'plural': {
            'one': {'stringUnit': {'state': 'translated', 'value': '%lld токен'}},
            'few': {'stringUnit': {'state': 'translated', 'value': '%lld токена'}},
            'many': {'stringUnit': {'state': 'translated', 'value': '%lld токенов'}},
            'other': {'stringUnit': {'state': 'translated', 'value': '%lld токена'}}}}}}}
        self.assertIsNone(localization.translation_problem('%lld tokens', entry, 'ru'))
        for field, value, expected in [('value', '', 'missing or empty'), ('value', '%@ токена', 'placeholder mismatch'), ('state', 'new', 'not marked translated')]:
            bad = copy.deepcopy(entry)
            bad['localizations']['ru']['variations']['plural']['few']['stringUnit'][field] = value
            self.assertEqual(localization.translation_problem('%lld tokens', bad, 'ru'), expected)

    def test_direct_units_and_empty_variations_remain_strict(self):
        self.assertIsNone(localization.translation_problem('Hello', {'localizations': {'ru': {'stringUnit': {'state': 'translated', 'value': 'Привет'}}}}, 'ru'))
        self.assertEqual(localization.translation_problem('Hello', {'localizations': {'ru': {'variations': {}}}}, 'ru'), 'missing or empty')

if __name__ == '__main__': unittest.main()
