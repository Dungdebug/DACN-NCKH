"""Offline Word report export with navigable HTML and machine-readable sections."""
from pathlib import Path
import argparse, json, re, base64, zipfile, html
from webapp.doc_parser import extract_docx_text
from webapp.report_structure import CAPTION, CHAPTER, NUMBER

IMAGE=re.compile(r'〔Ảnh: (media/[\w. -]+)〕')
def scan(path,out):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    text,_=extract_docx_text(Path(path))
    (out/'report.md').write_text(text,encoding='utf8')
    tree=[]
    stack=[]
    for part in text.split('\n\n'):
        m=re.match(r'^(#{1,6})\s+([^\n]+)$',part)
        if m or not tree:
            depth=len(m[1]) if m else 1
            name=m[2] if m else 'Mở đầu'
            while stack and stack[-1]['level']>=depth:
                stack.pop()
            node=dict(id=len(tree)+1,level=depth,title=name,parent=stack[-1]['id'] if stack else None,
                      path=[s['title'] for s in stack]+[name],blocks=[])
            stack.append(node)
            tree.append(node)
            if m:
                continue
        kind='caption' if CAPTION.match(part) else 'table' if '| :---' in part else 'list' if part.startswith('- ') else 'paragraph'
        stack[-1]['blocks'].append(dict(type=kind,text=part,media=IMAGE.findall(part)))
    (out/'structure.json').write_text(json.dumps(tree,indent=2,ensure_ascii=False),encoding='utf8')
    esc=html.escape
    nav=[]
    content=[]
    with zipfile.ZipFile(path) as z:
        def image(m):
            name='word/'+html.unescape(m[1])
            if not name.lower().endswith(('.png','.jpg','.jpeg','.gif')) or z.getinfo(name).file_size>16*1024**2:
                return m[0]
            fmt=name.rsplit('.',1)[1].lower().replace('jpg','jpeg')
            data=base64.b64encode(z.read(name)).decode()
            return f'<img loading="lazy" alt="{m[0]}" src="data:image/{fmt};base64,{data}">'
        for n in tree:
            i=n['id']
            title=esc(n['title'])
            level=n['level']
            nav.append(f'<a style="padding-left:{(level-1)*13+8}px" href="#s{i}">{title}</a>')
            content.append(f'<h{level} id="s{i}">{title}</h{level}>')
            for b in n['blocks']:
                if b['type']=='table':
                    content.append('<table>')
                    for j,row in enumerate(b['text'].splitlines()):
                        if j==1:
                            continue
                        tag='td' if j else 'th'
                        content.append('<tr>'+''.join(f'<{tag}>{esc(cell)}</{tag}>' for cell in row.strip('|').split('|'))+'</tr>')
                    content.append('</table>')
                else:
                    rendered=IMAGE.sub(image,esc(b['text']))
                    content.append(f'<p class="{b["type"]}">{rendered}</p>')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Báo cáo · Mục lục và nội dung</title><style>
body{margin:0;color:#172f40;font:17px/1.65 system-ui}aside{box-sizing:border-box;position:fixed;width:310px;inset:0 auto 0 0;overflow:auto;background:#edf4f4;padding:22px}a{display:block;text-decoration:none;color:#18494b;font-size:14px;line-height:1.5;padding:6px 3px}a:hover{background:#d4e9e7}main{margin-left:310px;padding:24px 6vw 110px;max-width:840px}h1,h2,h3{line-height:1.35;scroll-margin:25px}h1{font-size:26px;border-top:2px solid #11766b;padding-top:20px;margin-top:40px}h2{font-size:22px;color:#11675d}h3{font-size:18px}img{max-width:100%;vertical-align:middle}table{border-collapse:collapse;font-size:15px}th,td{padding:8px;border:1px solid #b6cfca}th{background:#eef7f5}.caption{color:#126859;font-size:15px}.list{margin:3px 0 3px 16px}p{overflow-wrap:anywhere}:target{background:#fff3c2}
@media(max-width:780px){aside{position:static;width:auto;max-height:35vh}main{margin:0;padding:16px}}
@media print{aside{display:none}main{margin:0;padding:0}}</style>'''
    (out/'report.html').write_text(page+'<aside><strong>MỤC LỤC</strong>'+''.join(nav)+'</aside><main>'+''.join(content)+'</main></html>',encoding='utf8')
    print('Chapters',sum(bool(CHAPTER.match(n['title'])) for n in tree),'numbered',sum(bool(NUMBER.match(n['title'])) for n in tree),'nodes',len(tree))
    return tree

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('file')
    parser.add_argument('--out',default='scan_output')
    args=parser.parse_args()
    scan(args.file,args.out)
