from IPython.display import HTML, display


NOTEBOOK_STYLE = """
<style>
/* Keep notebook cells in their normal position */

/* Limit only rendered Markdown width */
.jp-MarkdownOutput,
.jp-RenderedHTMLCommon {
    max-width: 900px !important;
    margin-left: 0 !important;
    margin-right: auto !important;
}
</style>
"""


def notebook_style():
    display(HTML(NOTEBOOK_STYLE))