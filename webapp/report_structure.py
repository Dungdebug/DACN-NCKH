"""Offline handling of numbered Word reports. No dependence on a report's topic."""
import re
import unicodedata

CHAPTER = re.compile(r'^(?:chương|chapter)\s+(\d+|[ivxlcdm]+)(?=\s|[:.\-–]|$)',re.I)
NUMBER = re.compile(r'^(\d+(?:\.\d+){1,5})(?:\.\s*|\s+)(?=[^\W\d_])')
CAPTION = re.compile(r'^(hình|bảng|figure|table)\s+(\d+(?:\.\d+)*)(?=[:.\s–-]|$)',re.I)
FRONT = {'mở đầu','lời mở đầu','lời cảm ơn','lời cam đoan','lời nhận xét','tài liệu tham khảo','kết luận','phụ lục','tóm tắt','abstract','references'}

def normalize_report(blocks):
    def clean(b):
        return re.sub(r'^#{1,6}\s+', '', b).strip()
    chapters=[clean(x) for x in blocks if x.startswith('#') and CHAPTER.match(clean(x))]
    if len(set(chapters))<2:
        return blocks
    result=[]
    front=True
    chapter=None
    numbered=1
    cover=[]
    for block in blocks:
        title=clean(block)
        heading=block.startswith('#')
        norm=' '.join(title.casefold().split())
        if re.fullmatch(r'(?:mục lục|danh mục|table of contents)(?: (?:hình|bảng|hình ảnh|bảng biểu|hình vẽ))?',norm):
            continue
        if re.fullmatch(r'[\s.…_]+',title):
            continue
        match=CHAPTER.match(title)
        if heading and (match or norm in FRONT):
            if front and cover:
                result.extend(["# Trang bìa", *(v for v in dict.fromkeys(cover) if not any(len(v)>12 and other.startswith(v) and other!=v and other[len(v):].isdigit() for other in cover))])
            front=False
            chapter=match[1] if match else None
            numbered=1
            result.append('# '+title)
        elif front:
            cover.append(title)
        elif CAPTION.match(title):
            result.append(title)
        elif heading and chapter:
            num=NUMBER.match(title)
            if num and num[1].split('.')[0]==chapter:
                numbered=num[1].count('.')+1
                result.append('#'*numbered+' '+num[1]+'. '+title[num.end():])
            else:
                result.append('#'*min(6,numbered+1)+' '+title)
        else:
            result.append(block)
    return result or blocks

def outline(chunks):
    """Restore heading-only parents for display without indexing empty evidence."""
    nodes={}
    for c in chunks:
        parts=c.section_path.split(' > ')
        for i,title in enumerate(parts):
            path=' > '.join(parts[:i+1])
            entry=nodes.setdefault(path,dict(path=path,level=i+1,count=0,pages=[],summary='',captions=[]))
            if i==len(parts)-1:
                entry['count']+=1
                entry['section_id']=c.section_id
                for line in c.text.splitlines():
                    if CAPTION.match(line) and line not in entry['captions']:
                        entry['captions'].append(line)
    return list(nodes.values())

def lookup(query,chunks,allowed):
    """Match complete locator requests only. Leave ordinary questions to the QA engine."""
    q=' '.join(unicodedata.normalize('NFC',query).casefold().strip(' .?!').split())
    m=re.fullmatch(r'(?:(?:cho tôi xem|cho biết|xem|liệt kê|nội dung|trình bày|toàn bộ nội dung) )?(chương|mục|hình|bảng)\s+(\d+(?:\.\d+)*)(?: (là gì|nói về gì|gồm những mục nào|có những mục nào|gồm các mục nào|gồm những gì|có nội dung gì))?',q)
    if not m:
        return
    kind,num,suffix=m.groups()
    if kind=='mục' and '.' not in num:
        return
    docs={}
    for c in chunks:
        if c.doc_id in allowed and c.doc_name.lower().endswith(('.docx','.doc')) and '_ss_' not in c.chunk_id:
            docs.setdefault(c.doc_id,[]).append(c)
    if not docs:
        return
    groups={}
    for did,items in docs.items():
        for c in items:
            if kind in ('hình','bảng'):
                for line in c.text.splitlines():
                    cap=CAPTION.match(line)
                    if cap and cap[1].casefold()==kind and cap[2]==num:
                        key=(did,c.section_path)
                        groups.setdefault(key,[]).append((c,line))
            else:
                parts=c.section_path.split(' > ')
                for idx,name in enumerate(parts):
                    hit=(CHAPTER if kind=='chương' else NUMBER).match(name)
                    if hit and hit[1]==num:
                        key=(did,' > '.join(parts[:idx+1]))
                        groups.setdefault(key,[]).append((c,parts[idx+1] if idx+1<len(parts) else ''))
                        break
    if not groups:
        if len(docs)!=len(allowed):
            return
        return f'Không tìm thấy {kind} {num} trong cấu trúc đã quét.',[]
    if len(groups)>1:
        return 'Có nhiều vị trí trùng số. Hãy chọn một tài liệu hoặc nêu rõ tên mục.\n\n'+'\n'.join('- '+rows[0][0].doc_name+' · '+path for (_,path),rows in groups.items()),[]
    (did,path),rows=next(iter(groups.items()))
    refs=[]
    lines=[]
    def add(c,text):
        refs.append(dict(doc_id=did,doc_name=c.doc_name,section=c.section,section_path=c.section_path,
                         chunk_id=c.chunk_id,text=c.text,index=len(refs)+1,page_number=None,
                         source_type='document',relevance_pct=100,score=1.0,is_section_exact=True))
        lines.append(text+f'\n\n[{len(refs)}]')
    if kind in ('hình','bảng'):
        c,label=rows[0]
        table=''
        if kind=='bảng':
            blocks=[b for x in docs[did] if x.section_id==c.section_id for b in x.text.split('\n\n') if b.startswith('| ') and '| :---' in b]
            if len(blocks)==1:
                table='\n\n'+blocks[0]
        add(c,label+table)
    elif (kind=='chương' or suffix and 'mục' in suffix) and any(child for c,child in rows):
        seen=set()
        for c,child in rows:
            if child and child not in seen:
                seen.add(child)
                add(c,'- '+child)
    else:
        used=0
        for c,_ in rows:
            if used+len(c.text)>16000 and refs:
                lines.append('Đã đạt giới hạn hiển thị. Hãy chọn một mục con để xem tiếp.')
                break
            add(c,c.text)
            used+=len(c.text)
    return '**'+path+'**\n\n'+'\n\n'.join(lines),refs
