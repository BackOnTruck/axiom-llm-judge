import lzma, base64, zlib, pickle, json

def zip_lcb(tests: list[dict[str, str]]):
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode('utf-8')

def unzip_lcb(zipped: str) -> list[dict[str, str]]:
    return json.loads(pickle.loads(zlib.decompress(base64.b64decode(zipped))))

def decompress_apps(b64: str):
    compressed = base64.b64decode(b64.encode('ascii'))
    return lzma.decompress(compressed).decode('utf-8')
