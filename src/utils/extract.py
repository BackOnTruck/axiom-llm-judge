class ExtractionError(RuntimeError):
    pass

def extract(tgt: str, delim: str='```'):
    '''Extract the first code block (default to Markdown code blocks)'''
    pos = tgt.find(delim)
    if pos == -1:
        raise ExtractionError(f'No occurence of {delim} in LLM response')

    tgt = tgt[pos + len(delim):]
    tgt = tgt[tgt.find('\n'):]

    pos = tgt.find(delim)
    if pos == -1:
        raise ExtractionError(f'1 occurence of {delim} in LLM response')

    return tgt[:pos].strip()
