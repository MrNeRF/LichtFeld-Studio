import re
STORAGE_SENTENCE = 'Your gallery storage limit has been reached. Delete scenes or cancel pending uploads first.'
STORAGE_PREFIX = 'gallery_storage:'

def byte_count(value):
    ...

def gallery_quota(facts):
    ...

def storage_requirement(size, facts, source_format='licht', replaced=0):
    ...

class GalleryStorageError(ValueError):

    def __init__(self, needed=None, free=None, quota=None):
        ...

def is_storage_error(message):
    ...

def is_localized_storage_message(message):
    ...

def storage_message(message):
    ...

def quota_message(facts):
    ...
