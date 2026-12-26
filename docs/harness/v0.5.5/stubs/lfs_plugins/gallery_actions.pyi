from .gallery_messages import tr
from .gallery_storage import gallery_quota, storage_requirement, GalleryStorageError, storage_message
FILE_PROBLEMS = {'MISSING', 'READING', 'UNVERIFIED', 'UNREADABLE', 'UNSUPPORTED', 'REPAIR_ONLY', 'UNSUPPORTED_NEWER', 'DIVERGED_COPIES', 'IDENTITY_CONFLICT', 'IDENTITY_MISMATCH', 'DUPLICATE', 'AMBIGUOUS'}

def prepared_upload_size(entry, facts):
    ...

def gallery_eligibility(entry, facts):
    ...

def gallery_actions(entry, facts):
    ...
