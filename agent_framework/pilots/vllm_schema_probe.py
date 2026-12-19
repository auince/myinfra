"""Subprocess entry point: inspect signatures without constructing an engine."""
import inspect
import json
import math
import sys

# Match the target worker's editable package import precedence.
if sys.path and sys.path[0] in ('', '-'):
    sys.path.pop(0)
if len(sys.argv) > 1 and sys.argv[1]:
    sys.path.insert(0, sys.argv[1])


def parameters(obj):
    result = {}
    signature = inspect.signature(obj).parameters
    for name, param in list(signature.items())[:512]:
        if name in ('self', 'cls') or param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = param.annotation
        if annotation is inspect.Parameter.empty:
            kind = 'unspecified'
        elif isinstance(annotation, str):
            kind = annotation[:160]
        else:
            kind = str(annotation)[:160]
        default = param.default
        required = default is inspect.Parameter.empty
        if default is None or type(default) in (str, bool, int) or type(default) is float and math.isfinite(default):
            value = default[:160] if isinstance(default, str) else default
        else:
            value = None
        result[name] = {'type': kind, 'required': required, 'default': value,
                        'default_available': not required and (default is None or type(default) in (str, bool, int) or type(default) is float and math.isfinite(default))}
    return {"parameters": result, "truncated": len(signature) > 512}


def main():
    try:
        import vllm
    except Exception:
        print(json.dumps({'status': 'unavailable'}))
        return
    out = {'status': 'ok', 'version': getattr(vllm, '__version__', None), 'classes': {}}
    for name in ('EngineArgs', 'AsyncEngineArgs', 'LLM'):
        try:
            cls = getattr(vllm, name)
            out['classes'][name] = parameters(cls.__init__)
        except Exception:
            pass
    print(json.dumps(out, allow_nan=False))


if __name__ == '__main__':
    main()
