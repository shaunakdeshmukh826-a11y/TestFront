import os
import json
import ast
import re
import pandas as pd

# ============================================================
# SETTINGS
# ============================================================

RAW_FOLDER = r"C:\Users\user\OneDrive\Desktop\Creation\python\python\final\jsonl\train"

OUTPUT_FOLDER = r"C:\Users\user\Desktop\Creation"

MAX_RECORDS = 50000

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# OUTPUT FILES
# ============================================================

CLEAN_FILE = os.path.join(
    OUTPUT_FOLDER,
    "clean_dataset.csv"
)

FEATURE_FILE = os.path.join(
    OUTPUT_FOLDER,
    "feature_dataset.csv"
)


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(code):

    features = {
        "lines_of_code": len(code.splitlines()),
        "blank_lines": 0,
        "comment_lines": 0,
        "characters": len(code),
        "num_functions": 0,
        "num_classes": 0,
        "num_imports": 0,
        "num_variables": 0,
        "num_loops": 0,
        "num_conditions": 0,
        "num_try_blocks": 0,
        "num_exceptions": 0,
        "num_returns": 0,
        "num_calls": 0,
        "max_nesting_depth": 0,
        "cyclomatic_complexity": 1,
        "ast_valid": 0
    }

    # -------------------------------
    # Basic line features
    # -------------------------------

    for line in code.splitlines():

        stripped = line.strip()

        if not stripped:
            features["blank_lines"] += 1

        if stripped.startswith("#"):
            features["comment_lines"] += 1

    # -------------------------------
    # Python AST
    # -------------------------------

    try:

        tree = ast.parse(code)

        features["ast_valid"] = 1

    except (SyntaxError, ValueError, TypeError):

        return features

    # -------------------------------
    # AST analyzer
    # -------------------------------

    class Analyzer(ast.NodeVisitor):

        def __init__(self):

            self.functions = 0
            self.classes = 0
            self.imports = 0
            self.variables = 0
            self.loops = 0
            self.conditions = 0
            self.try_blocks = 0
            self.exceptions = 0
            self.returns = 0
            self.calls = 0

            self.depth = 0
            self.max_depth = 0

            self.complexity = 1

        def enter(self):

            self.depth += 1

            if self.depth > self.max_depth:
                self.max_depth = self.depth

        def leave(self):

            self.depth -= 1

        def visit_FunctionDef(self, node):

            self.functions += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_AsyncFunctionDef(self, node):

            self.functions += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_ClassDef(self, node):

            self.classes += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_Import(self, node):

            self.imports += 1
            self.generic_visit(node)

        def visit_ImportFrom(self, node):

            self.imports += 1
            self.generic_visit(node)

        def visit_Assign(self, node):

            self.variables += len(node.targets)
            self.generic_visit(node)

        def visit_AnnAssign(self, node):

            self.variables += 1
            self.generic_visit(node)

        def visit_For(self, node):

            self.loops += 1
            self.complexity += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_While(self, node):

            self.loops += 1
            self.complexity += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_If(self, node):

            self.conditions += 1
            self.complexity += 1

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_Try(self, node):

            self.try_blocks += 1
            self.complexity += len(node.handlers)

            self.enter()
            self.generic_visit(node)
            self.leave()

        def visit_ExceptHandler(self, node):

            self.exceptions += 1
            self.generic_visit(node)

        def visit_Return(self, node):

            self.returns += 1
            self.generic_visit(node)

        def visit_Call(self, node):

            self.calls += 1
            self.generic_visit(node)

    analyzer = Analyzer()

    analyzer.visit(tree)

    features["num_functions"] = analyzer.functions
    features["num_classes"] = analyzer.classes
    features["num_imports"] = analyzer.imports
    features["num_variables"] = analyzer.variables
    features["num_loops"] = analyzer.loops
    features["num_conditions"] = analyzer.conditions
    features["num_try_blocks"] = analyzer.try_blocks
    features["num_exceptions"] = analyzer.exceptions
    features["num_returns"] = analyzer.returns
    features["num_calls"] = analyzer.calls
    features["max_nesting_depth"] = analyzer.max_depth
    features["cyclomatic_complexity"] = analyzer.complexity

    return features


# ============================================================
# QUALITY LABEL
# ============================================================

def create_quality_label(row):

    complexity = row["cyclomatic_complexity"]
    lines = row["lines_of_code"]

    if complexity <= 5 and lines <= 50:
        return 0

    elif complexity <= 10 and lines <= 150:
        return 1

    else:
        return 2


# ============================================================
# FIND JSONL FILES
# ============================================================

jsonl_files = []

for filename in os.listdir(RAW_FOLDER):

    if filename.lower().endswith(".jsonl"):

        jsonl_files.append(
            os.path.join(RAW_FOLDER, filename)
        )

jsonl_files.sort()

print("=" * 60)
print("CodeAid Next Gen Dataset Generator")
print("=" * 60)

print("\nDataset location:")
print(RAW_FOLDER)

print("\nJSONL files found:", len(jsonl_files))

for file in jsonl_files:

    print(
        " -",
        os.path.basename(file)
    )


if len(jsonl_files) == 0:

    print("\nERROR: No JSONL files found.")
    print("Check the folder path.")

    exit()


# ============================================================
# READ DATA
# ============================================================

records = []

total = 0
valid = 0
invalid = 0


print("\nStarting extraction...\n")


for file_path in jsonl_files:

    print(
        "Processing:",
        os.path.basename(file_path)
    )

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as file:

        for line in file:

            if valid >= MAX_RECORDS:

                break

            total += 1

            try:

                data = json.loads(line)

            except json.JSONDecodeError:

                invalid += 1
                continue

            # ------------------------------------------------
            # CodeSearchNet fields
            # ------------------------------------------------

            code = data.get(
                "code",
                data.get(
                    "original_string",
                    ""
                )
            )

            docstring = data.get(
                "docstring",
                ""
            )

            language = data.get(
                "language",
                "Python"
            )

            function_name = data.get(
                "func_name",
                ""
            )

            repository = data.get(
                "repo",
                ""
            )

            path = data.get(
                "path",
                ""
            )

            # ------------------------------------------------
            # Clean code
            # ------------------------------------------------

            if not isinstance(code, str):
                continue

            code = code.strip()

            if len(code) < 20:
                continue

            # ------------------------------------------------
            # Clean docstring
            # ------------------------------------------------

            if not isinstance(docstring, str):

                docstring = ""

            docstring = re.sub(
                r"\s+",
                " ",
                docstring
            ).strip()

            # ------------------------------------------------
            # Features
            # ------------------------------------------------

            features = extract_features(code)

            if features["ast_valid"] == 0:

                continue

            # ------------------------------------------------
            # Create record
            # ------------------------------------------------

            record = {

                "language": language,

                "function_name": function_name,

                "repository": repository,

                "path": path,

                "code": code,

                "docstring": docstring,

                **features

            }

            records.append(record)

            valid += 1

            if valid % 5000 == 0:

                print(
                    f"Records collected: {valid:,}"
                )

        if valid >= MAX_RECORDS:

            break


# ============================================================
# DATAFRAME
# ============================================================

print("\nCreating dataset...")

df = pd.DataFrame(records)

print(
    "Records collected:",
    len(df)
)


# ============================================================
# REMOVE DUPLICATES
# ============================================================

before = len(df)

df = df.drop_duplicates(
    subset=["code"]
)

print(
    "Duplicates removed:",
    before - len(df)
)


# ============================================================
# RESET INDEX
# ============================================================

df = df.reset_index(drop=True)

df.insert(
    0,
    "id",
    range(1, len(df) + 1)
)


# ============================================================
# QUALITY LABEL
# ============================================================

df["quality_label"] = df.apply(
    create_quality_label,
    axis=1
)


# ============================================================
# SAVE CLEAN DATASET
# ============================================================

clean_columns = [

    "id",
    "language",
    "function_name",
    "repository",
    "path",

    "code",
    "docstring",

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

    "quality_label"
]


clean_df = df[clean_columns]

clean_df.to_csv(
    CLEAN_FILE,
    index=False
)


# ============================================================
# ML DATASET
# ============================================================

feature_columns = [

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
    "cyclomatic_complexity"

]


feature_df = clean_df[
    feature_columns + ["quality_label"]
]

feature_df.to_csv(
    FEATURE_FILE,
    index=False
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)

print("DATASET CREATED SUCCESSFULLY")

print("=" * 60)

print(
    "\nFinal records:",
    len(clean_df)
)

print(
    "\nClean dataset:"
)

print(CLEAN_FILE)

print(
    "\nML feature dataset:"
)

print(FEATURE_FILE)

print(
    "\nQuality labels:"
)

print(
    clean_df["quality_label"].value_counts()
)

print("\nFirst 5 rows:")

print(
    clean_df.head()
)

print("\nDONE!")