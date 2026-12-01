import markdown, weasyprint, pathlib
here = pathlib.Path(__file__).parent
html = markdown.markdown((here / 'RESULTS_gqa_simple_v7.md').read_text(), extensions=['tables'])
css = '''@page{size:letter;margin:.6in} body{font-family:DejaVu Sans,sans-serif;font-size:9pt;line-height:1.35}
h1{font-size:15pt} h2{font-size:12pt;border-bottom:1px solid #ccc} h3{font-size:10.5pt} img{max-width:100%}
table{border-collapse:collapse;margin:6px 0} td,th{border:1px solid #bbb;padding:2px 6px} th{background:#eee} code{font-size:8pt}'''
weasyprint.HTML(string=f'<html><body>{html}</body></html>', base_url=str(here)).write_pdf(here / 'RESULTS_gqa_simple_v7.pdf', stylesheets=[weasyprint.CSS(string=css)])
