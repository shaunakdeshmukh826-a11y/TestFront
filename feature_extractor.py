import ast
import io
import tokenize
import pandas as pd


FEATURE_COLUMNS = [
    "lines_of_code",
    "blank_lines",
    "comment_lines",
    "characters",
    "num_functions",
    "num_classes",
    "num_imports",
    "num_variables",
    "num_loops",
    "num_conditions",
    "num_try_blocks",
    "num_exceptions",
    "num_returns",
    "num_calls",
    "max_nesting_depth",
    "cyclomatic_complexity",
]


class CodeFeatureExtractor(ast.NodeVisitor):
    def __init__(self, source_code):
        self.source_code = source_code

        self.num_functions = 0
        self.num_classes = 0
        self.num_imports = 0
        self.num_variables = 0
        self.num_loops = 0
        self.num_conditions = 0
        self.num_try_blocks = 0
        self.num_exceptions = 0
        self.num_returns = 0
        self.num_calls = 0

        self.current_depth = 0
        self.max_nesting_depth = 0

        # Base cyclomatic complexity = 1
        self.cyclomatic_complexity = 1

    # -------------------------
    # Functions
    # -------------------------
    def visit_FunctionDef(self, node):
        self.num_functions += 1
        self._visit_nested(node)

    def visit_AsyncFunctionDef(self, node):
        self.num_functions += 1
        self._visit_nested(node)

    # -------------------------
    # Classes
    # -------------------------
    def visit_ClassDef(self, node):
        self.num_classes += 1
        self._visit_nested(node)

    # -------------------------
    # Imports
    # -------------------------
    def visit_Import(self, node):
        self.num_imports += len(node.names)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        self.num_imports += len(node.names)
        self.generic_visit(node)

    # -------------------------
    # Variables
    # -------------------------
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.num_variables += 1
        self.generic_visit(node)

    # -------------------------
    # Loops
    # -------------------------
    def visit_For(self, node):
        self.num_loops += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    def visit_AsyncFor(self, node):
        self.num_loops += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    def visit_While(self, node):
        self.num_loops += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    # -------------------------
    # Conditions
    # -------------------------
    def visit_If(self, node):
        self.num_conditions += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    def visit_IfExp(self, node):
        self.num_conditions += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    # -------------------------
    # Try / Except
    # -------------------------
    def visit_Try(self, node):
        self.num_try_blocks += 1
        self._visit_nested(node)

    def visit_ExceptHandler(self, node):
        self.num_exceptions += 1
        self.cyclomatic_complexity += 1
        self._visit_nested(node)

    # -------------------------
    # Return
    # -------------------------
    def visit_Return(self, node):
        self.num_returns += 1
        self.generic_visit(node)

    # -------------------------
    # Function calls
    # -------------------------
    def visit_Call(self, node):
        self.num_calls += 1
        self.generic_visit(node)

    # -------------------------
    # Boolean conditions
    # -------------------------
    def visit_BoolOp(self, node):
        # and/or introduce additional decision paths
        self.cyclomatic_complexity += max(0, len(node.values) - 1)
        self.generic_visit(node)

    # -------------------------
    # Nesting depth
    # -------------------------
    def _visit_nested(self, node):
        self.current_depth += 1

        if self.current_depth > self.max_nesting_depth:
            self.max_nesting_depth = self.current_depth

        for child in ast.iter_child_nodes(node):
            self.visit(child)

        self.current_depth -= 1


def count_lines(source_code):
    lines = source_code.splitlines()

    lines_of_code = sum(
        1 for line in lines
        if line.strip()
    )

    blank_lines = sum(
        1 for line in lines
        if not line.strip()
    )

    comment_lines = 0

    try:
        tokens = tokenize.generate_tokens(
            io.StringIO(source_code).readline
        )

        for token in tokens:
            if token.type == tokenize.COMMENT:
                comment_lines += 1

    except (tokenize.TokenError, IndentationError):
        pass

    return lines_of_code, blank_lines, comment_lines


def extract_features(source_code):
    if not isinstance(source_code, str):
        raise TypeError("source_code must be a string")

    try:
        tree = ast.parse(source_code)
    except SyntaxError as e:
        raise ValueError(f"Invalid Python code: {e}")

    lines_of_code, blank_lines, comment_lines = count_lines(source_code)

    extractor = CodeFeatureExtractor(source_code)
    extractor.visit(tree)

    features = {
        "lines_of_code": lines_of_code,
        "blank_lines": blank_lines,
        "comment_lines": comment_lines,
        "characters": len(source_code),
        "num_functions": extractor.num_functions,
        "num_classes": extractor.num_classes,
        "num_imports": extractor.num_imports,
        "num_variables": extractor.num_variables,
        "num_loops": extractor.num_loops,
        "num_conditions": extractor.num_conditions,
        "num_try_blocks": extractor.num_try_blocks,
        "num_exceptions": extractor.num_exceptions,
        "num_returns": extractor.num_returns,
        "num_calls": extractor.num_calls,
        "max_nesting_depth": extractor.max_nesting_depth,
        "cyclomatic_complexity": extractor.cyclomatic_complexity,
    }

    # Guarantee the exact feature order expected by the model
    return pd.DataFrame(
        [[features[column] for column in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )


if __name__ == "__main__":

    sample_code = '''
def hello(name):
    for i in range(10):
        if i % 2 == 0:
            print(name, i)
'''

    result = extract_features(sample_code)

    print("\nExtracted Features:")
    print(result.to_string(index=False))