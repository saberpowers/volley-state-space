# Collaboration guidelines

- Keep code and documentation minimal. Limit each diff to the requested change so it's easy to review.
- Follow PEP 8 for Python code, with a maximum line length of 99 characters.
- Declare every third-party package we import directly as a dependency in `pyproject.toml`.
- Use keyword arguments when calling project functions. Positional arguments are fine when the function takes only one argument or the argument name adds no clarity.
- Use Polars for tabular data processing.
- In multiline Polars DataFrame chains, put the input on its own line and start each method on a new line with the dots aligned.
- Prefix logical variables with `is_`.
- In Quarto documents, keep each prose paragraph on one source line. Equations may span lines for readability.
- In LaTeX, use column vectors (`\vec x`) and write row vectors as transposes (`\vec x^\intercal`).
- Discuss design decisions in chat before implementation. Reserve Plan mode for larger architectural decisions.
- Implement one agreed-upon increment at a time.
- Verify each increment and report the results when presenting the diff for review.
- Address feedback and wait for the user's approval before starting the next increment.
- Preserve the user's edits.
