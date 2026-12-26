import copy
import json
import time
import lichtfeld as lf
EMPTY = {'positive': 'none', 'negative': 'none', 'inverted': False}

def effective(profile, mode, action):
    ...

def conflicts(profile, catalog):
    ...

def shoulder_navigation_preset(profile, catalog, scope):
    ...

class GamepadBindingsSection:

    def __init__(self, owner, model):
        ...

    @staticmethod
    def tr(key):
        ...

    def profile_token(self):
        ...

    def unchanged(self, token):
        ...

    def profile(self):
        ...

    def set_scope(self, value):
        ...

    def cancel(self):
        ...

    def save(self, profile, expected=None):
        ...

    def change(self, action, binding):
        ...

    def edit(self, action, operation):
        ...

    def finish_capture(self):
        ...

    def sample(self):
        ...

    def apply_shoulder_preset(self):
        ...

    def reset(self):
        ...

    def sync(self):
        ...
