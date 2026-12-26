import lichtfeld as lf
from .types import Operator
from .layouts.menus import register_menu, menu_operator, menu_separator
from .bug_report_panel import request_bug_report_open

class GettingStartedOperator(Operator):
    label = 'menu.help.getting_started'
    description = 'Show the Getting Started guide'

    def execute(self, context) -> set:
        ...

class AboutOperator(Operator):
    label = 'menu.help.about'
    description = 'Show About dialog'

    def execute(self, context) -> set:
        ...

class GalleryTransfersOperator(Operator):
    label = 'gallery.transfer.action.details'
    description = 'Show gallery transfers'

    def execute(self, context) -> set:
        ...

class PortalConnectionOperator(Operator):
    label = 'portal.status.connect'
    description = 'Connect or disconnect the LichtFeld Portal account'

    def execute(self, context) -> set:
        ...

class BugReportOperator(Operator):
    label = 'bugreport.menu'
    description = 'Open the in-app bug report form'

    def execute(self, context) -> set:
        ...

@register_menu
class HelpMenu:
    label = 'menu.help'
    location = 'MENU_BAR'
    order = 0

    def menu_items(self):
        ...

def register():
    ...

def unregister():
    ...
