import markdown
from fpdf import FPDF, HTMLMixin

class HTML2PDF(FPDF, HTMLMixin):
    def header(self):
        self.set_font('helvetica', 'B', 12)
        self.cell(0, 10, 'Aegis X - Comprehensive Deepfake Forensic Architecture', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def main():
    # Read the markdown file
    with open('AegisX_Comprehensive_Guide.md', 'r', encoding='utf-8') as f:
        md_text = f.read()

    # Convert markdown to HTML
    html = markdown.markdown(md_text)
    
    # Pre-process HTML slightly for fpdf compatibility (e.g., changing some tags if needed)
    # FPDF's HTMLMixin handles basic h1-h6, p, b, i, u, ul, li well.
    # We replace strict markdown structures that might not render well.
    html = html.replace('<h2>', '<br><font size="14"><b>').replace('</h2>', '</b></font><br>')
    html = html.replace('<h3>', '<br><font size="12"><b>').replace('</h3>', '</b></font><br>')
    html = html.replace('<h1>', '<font size="18"><b>').replace('</h1>', '</b></font><br><br>')

    # Initialize PDF
    pdf = HTML2PDF()
    pdf.add_page()
    pdf.set_font('helvetica', '', 10)
    
    # Write HTML
    pdf.write_html(html)
    
    # Save PDF
    pdf.output('AegisX_Comprehensive_Guide.pdf')

if __name__ == '__main__':
    main()
