import lichtfeld as lf
from .types import Panel
from .panels import panel_class

@panel_class('about')
class AboutPanel(Panel):

    def on_bind_model(self, ctx):
        ...

    def on_mount(self, doc):
        ...
