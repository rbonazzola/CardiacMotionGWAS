import re

def fix_booktabs_commands(latex_code):
    return (
        latex_code
        .replace(r"\toprule", r"\hline")
        .replace(r"\midrule", r"\hline")
        .replace(r"\bottomrule", r"\hline")
    )


def remove_inline_math_dollars(latex_code):
    """
    Replaces math-mode delimiters '$...$' within the LaTeX code
    with just the raw content or wrapped in \text{...}, depending on the context.
    """
    import re

    # Reemplaza $x$ por \text{x} (opcional, si querés mantener formato)
    return re.sub(r'\$(.+?)\$', r'\\text{\1}', latex_code)



def latex_table_to_katex_array(latex_table):
    # Extract the tabular content
    tabular_match = re.search(r"\\begin{tabular}{([^}]*)}(.*?)\\end{tabular}", latex_table, re.DOTALL)
    if not tabular_match:
        raise ValueError("No valid tabular environment found.")

    col_format = tabular_match.group(1).replace("l", "c").replace("r", "c")  # center all columns
    content = tabular_match.group(2).strip()

    # Split into lines and clean
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    array_lines = []
    for line in lines:
        if r"\hline" in line:
            array_lines.append(r"\hline")
        else:
            row = line.rstrip(r"\\").strip()
            array_lines.append(row + r" \\")  # ensure correct line break

    # Build array block
    array_body = "\n".join(array_lines)

    # Wrap in KaTeX-compatible $$ environment
    katex_block = f"""$$
\\begin{{array}}{{|{col_format}|}}
{array_body}
\\end{{array}}
$$"""

    katex_block = fix_booktabs_commands(katex_block)
    katex_block = remove_inline_math_dollars(katex_block)
    
    return katex_block
