#!/usr/bin/env python3
"""
Simple Markdown to HTML converter
Creates an HTML file that can be opened in browser and printed to PDF
"""

import markdown
from pathlib import Path

def convert_md_to_html(md_file_path, html_file_path):
    """
    Convert markdown file to HTML
    """
    try:
        # Read the markdown file
        with open(md_file_path, 'r', encoding='utf-8') as file:
            md_content = file.read()
        
        # Convert markdown to HTML
        md = markdown.Markdown(extensions=['codehilite', 'fenced_code', 'tables'])
        html_body = md.convert(md_content)
        
        # Add CSS styling for professional appearance
        css_style = """
        <style>
        body {
            font-family: 'Times New Roman', serif;
            font-size: 12pt;
            line-height: 1.6;
            max-width: 8.5in;
            margin: 1in auto;
            padding: 0 1in;
            color: #333;
            background-color: white;
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            font-size: 24pt;
            text-align: center;
            margin-bottom: 30px;
        }
        h2 {
            color: #34495e;
            margin-top: 40px;
            margin-bottom: 15px;
            font-size: 16pt;
            border-left: 4px solid #3498db;
            padding-left: 10px;
        }
        p {
            text-align: justify;
            margin-bottom: 12px;
        }
        code {
            background-color: #f8f9fa;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'Courier New', monospace;
            font-size: 10pt;
            border: 1px solid #e9ecef;
        }
        pre {
            background-color: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #3498db;
            overflow-x: auto;
            font-family: 'Courier New', monospace;
            font-size: 10pt;
            line-height: 1.4;
            margin: 20px 0;
            border: 1px solid #e9ecef;
        }
        strong {
            color: #2c3e50;
            font-weight: bold;
        }
        ul, ol {
            margin: 15px 0;
            padding-left: 30px;
        }
        li {
            margin: 8px 0;
        }
        hr {
            border: none;
            border-top: 2px solid #bdc3c7;
            margin: 40px 0;
        }
        .question-points {
            color: #e74c3c;
            font-weight: bold;
        }
        @media print {
            body {
                margin: 0.75in;
                padding: 0;
            }
            h1 {
                page-break-after: avoid;
            }
            h2 {
                page-break-after: avoid;
                margin-top: 30px;
            }
            pre {
                page-break-inside: avoid;
                margin: 15px 0;
            }
            .page-break {
                page-break-before: always;
            }
        }
        </style>
        """
        
        # Create complete HTML document
        full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Machine Learning Advanced Concepts - Q&A with Visualizations</title>
    {css_style}
</head>
<body>
    {html_body}
</body>
</html>"""
        
        # Write HTML file
        with open(html_file_path, 'w', encoding='utf-8') as file:
            file.write(full_html)
        
        print(f"✅ Successfully converted to HTML: {html_file_path}")
        print(f"📂 Location: {Path(html_file_path).absolute()}")
        print(f"💡 To convert to PDF:")
        print(f"   1. Open {html_file_path} in your web browser")
        print(f"   2. Press Ctrl+P (or Cmd+P on Mac)")
        print(f"   3. Choose 'Save as PDF' as destination")
        print(f"   4. Adjust margins if needed and save")
        
        return True
        
    except Exception as e:
        print(f"❌ Error converting markdown to HTML: {e}")
        return False

if __name__ == "__main__":
    # Define file paths
    md_file = "ml_advanced_concepts_qa.md"
    html_file = "ml_advanced_concepts_qa.html"
    
    # Check if markdown file exists
    if not Path(md_file).exists():
        print(f"❌ Markdown file not found: {md_file}")
        exit(1)
    
    # Convert to HTML
    success = convert_md_to_html(md_file, html_file)
    
    if not success:
        print("❌ Failed to create HTML")
        exit(1)