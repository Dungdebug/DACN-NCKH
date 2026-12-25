from webapp.local_evidence import improve
def ask(q,text,mode="hybrid_sa_cms"):
    return improve(dict(answer='old',citations=[dict(text=text,index=5)]),q,mode)['answer']

def test_years():
    text="Năm 2023 doanh thu 50 tỷ. Năm 2024 doanh thu 70 tỷ."
    a=ask("So sánh doanh thu năm 2023 và 2024",text)
    assert '50 tỷ' in a and '70 tỷ' in a
    assert 'Chưa đủ' in ask("Doanh thu năm 2025 bao nhiêu?",text)
    assert ask("Doanh thu năm 2024 bao nhiêu?",text,'full_context')=='old'

def test_table():
    a=ask('Doanh thu 2024 bao nhiêu?', '| Chỉ tiêu | 2023 | 2024 |\n|---|---|---|\n| Doanh thu | 40 tỷ | 89 tỷ |')
    assert '89 tỷ' in a and '40 tỷ' not in a

def test_conflict():
    a=ask('Doanh thu 2024 bao nhiêu?', 'Doanh thu 2024 là 3 tỷ. Doanh thu 2024 là 4 tỷ.')
    assert 'khác nhau' in a and '3 tỷ' in a and '4 tỷ' in a

def test_list():
    a=ask("Hồ sơ gồm những gì?", "Hồ sơ gồm:\n- Đơn đăng ký\n- Bản sao bằng\n- Ảnh thẻ\nĐoạn khác")
    assert "Ảnh thẻ" in a and "Đoạn khác" not in a

def test_partial():
    a=ask('Doanh thu và lợi nhuận năm 2024 bao nhiêu?', 'Doanh thu 2024 là 8 tỷ.')
    assert '8 tỷ' in a and 'Chưa đủ' in a

if __name__=="__main__":
    for test in (test_years,test_table,test_conflict,test_list,test_partial):
        test()
        print("PASS",test.__name__)
