from typing import Any
import copy
import json
import uuid
import lichtfeld as lf
FORMAT = 'lichtfeld.gamepad-profile'
MAX_IMPORT_BYTES: Any

def profile_export(profile):
    ...

def profile_import(value):
    ...

class GamepadProfilesSection:

    def __init__(self, owner, model):
        ...

    @staticmethod
    def tr(key):
        ...

    def mount(self, document):
        ...

    def _intent(self, value):
        ...

    def toggle(self):
        ...

    def snapshot(self):
        ...

    def sync(self, force=False):
        ...

    def label(self, profile):
        ...

    def save(self, library, expected):
        ...

    def select(self, identifier):
        ...

    def valid_device(self):
        ...

    def remembered(self):
        ...

    def remember(self, enabled):
        ...

    def error(self, key):
        ...

    def action(self, operation):
        ...

    def export(self, profile):
        ...
