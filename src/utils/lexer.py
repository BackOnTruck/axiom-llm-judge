from pygments import lex
from pygments.lexers.c_cpp import CppLexer
from pygments.lexers.jvm import JavaLexer
from pygments.lexers.python import PythonLexer
from pygments.token import Comment

lexers = {
    "cpp": CppLexer(),
    "java": JavaLexer(),
    "python": PythonLexer(),
}

def raw_tok(code: str, lang: str):
    if not lang in lexers:
        raise ValueError(f"Unsupported language: {lang}")

    return list(lex(code, lexers[lang]))

def tokenize(code: str, lang: str):
    '''
    Tokenize `code` by programming language `lang`. Only C++/Java/Python are supported.
    **WARNING**: whitespace is discarded; this is designed for metric computation, instead of program post-processing.
    '''
    tokens = raw_tok(code, lang)
    return [value for _, value in tokens if value.strip()]

def filter_code(code: str, lang: str):
    'Remove comments from `code`, and invalidate `code` shorter than 200 non-whitespace tokens or 11 lines of code'
    tokens = raw_tok(code, lang)
    types_to_remove = {
        Comment.Single,
        Comment.Multiline,
        Comment.Special
    }

    count = 0
    final_code: list[str] = []
    for ttype, text in tokens:
        if ttype not in types_to_remove:
            final_code.append(text)
            count += bool(text.strip())

    joined = ''.join(final_code)
    return joined if count > 200 and joined.count('\n') > 9 else ''
