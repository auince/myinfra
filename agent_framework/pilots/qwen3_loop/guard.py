"""Verify the Qwen3 graph policy syntax without importing generated code."""
import ast
import re
import textwrap

MODE = 'self.compilation_config.cudagraph_mode'
SIZES = 'self.compilation_config.cudagraph_capture_sizes'
GRAPH = {'CUDAGraphMode.FULL', 'CUDAGraphMode.FULL_DECODE_ONLY'}
FIELDS = {
    'self.model_config', 'self.parallel_config', 'self.scheduler_config', 'self.compilation_config',
    'self.model_config.model', 'self.model_config.model.lower', 'self.model_config.dtype',
    'self.model_config.quantization', 'self.model_config.max_model_len', 'self.model_config.enforce_eager',
    'self.parallel_config.tensor_parallel_size', 'self.scheduler_config.max_num_seqs',
    'self.optimization_level', 'self.compilation_config.mode', 'torch.bfloat16', 'CompilationMode.NONE',
    'CUDAGraphMode.NONE', 'OptimizationLevel.O1', 'logger.info', MODE, SIZES,
} | GRAPH
SYNTAX = (ast.Module, ast.If, ast.Assign, ast.Expr, ast.Call, ast.Compare, ast.BoolOp,
          ast.UnaryOp, ast.Attribute, ast.Name, ast.Constant, ast.List, ast.Tuple,
          ast.Load, ast.Store, ast.Not, ast.And, ast.Eq, ast.NotEq, ast.Is,
          ast.IsNot, ast.In, ast.NotIn, ast.LtE, ast.GtE)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def call_allowed(node):
    if node.keywords:
        return False
    target = ast.unparse(node.func)
    if target == 'self.model_config.model.lower':
        return not node.args
    if target == 'logger.info' and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
        msg = node.args[0].value
        return isinstance(msg, str) and msg.startswith('ASTRA_L40') and msg.isprintable()
    return False


def check_source(answer):
    if not isinstance(answer, str) or len(answer) > 24000:
        raise ValueError("invalid proposal size")
    blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)\n[ \t]*```', answer, re.S)
    require(len(blocks) == 1 and len(blocks[0]) < 5000, 'expected one short policy block')
    code = textwrap.dedent(blocks[0].strip('\n'))
    tree = ast.parse(code)
    require(len(tree.body) == 1 and isinstance(tree.body[0], ast.If), 'require conditional policy')
    root = tree.body[0]
    for node in ast.walk(tree):
        require(type(node) in SYNTAX, 'unsupported expression ' + type(node).__name__)
        if isinstance(node, ast.If):
            require(not node.orelse, 'no alternate branch')
        if isinstance(node, ast.Name):
            require(node.id in {'self', 'logger', 'CUDAGraphMode', 'CompilationMode',
                                'OptimizationLevel', 'torch'}, 'unexpected symbol')
        if isinstance(node, ast.Call):
            require(call_allowed(node), 'unexpected function call')
        if isinstance(node, ast.Attribute):
            require(ast.unparse(node) in FIELDS, 'unexpected attribute')
        if isinstance(node, ast.Assign):
            require(len(node.targets) == 1, 'one assignment only')
            key = ast.unparse(node.targets[0])
            value = ast.unparse(node.value)
            if key == SIZES:
                require(value == '[1, 2, 3, 4]' and any(
                    isinstance(child, ast.If) and node in child.body
                    and ast.unparse(child.test) == SIZES + ' is None' for child in root.body
                ), 'explicit capture sizes must be preserved')
            else:
                require(key == MODE and value in GRAPH, 'unsupported assignment')
    require(isinstance(root.test, ast.BoolOp), 'incomplete conditions')
    clauses = {ast.unparse(v) for v in root.test.values}
    required = {
        MODE + ' is None',
        "self.compilation_config.mode == CompilationMode.NONE",
        "self.model_config.dtype == torch.bfloat16",
        "self.model_config.quantization is None",
        "self.parallel_config.tensor_parallel_size == 1",
        "self.model_config.max_model_len == 2048",
        "self.scheduler_config.max_num_seqs == 4",
        "'qwen3-4b' in self.model_config.model.lower()",
    }
    eager = {'not self.model_config.enforce_eager', 'self.model_config.enforce_eager is False',
             'self.model_config.enforce_eager is not True'}
    require(required <= clauses and clauses & eager, 'policy must match the local path and preserve overrides')
    require(sum(isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == MODE
                for n in ast.walk(tree)) == 1, 'one mode assignment required')
    assignments = [i for i, child in enumerate(root.body) if isinstance(child, ast.Assign)
                   and ast.unparse(child.targets[0]) == MODE]
    require(len(assignments) == 1, "unreachable mode assignment")
    require(any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                and ast.unparse(n.value.func) == "logger.info"
                for n in root.body[assignments[0]+1:]), "missing activation log")
    return code
