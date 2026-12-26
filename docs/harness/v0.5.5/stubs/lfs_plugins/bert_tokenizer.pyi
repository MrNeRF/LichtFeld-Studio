import gzip
import hashlib
import unicodedata
from _lfs_path_io import Path

def _chinese(code):
    ...

def _basic_tokens(text):
    ...

class BertTokenizer:

    def __init__(self, vocabulary):
        ...

    @classmethod
    def load(cls):
        ...

    def _wordpiece(self, word):
        ...

    def encode(self, text):
        ...
VOCAB_SHA256 = '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
