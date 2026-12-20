from streamlit.testing.v1 import AppTest


def test_research_report_and_attribution_links():
    app = AppTest.from_string("from dashboard.views.methodology import render\nrender()")
    app.run()
    assert not app.exception
    assert app.selectbox[0].value == "低换手率研究报告"
    assert any("?guide=LOWTURN_FUNDAMENTALS.md" in block.value for block in app.markdown)
    assert sum(element.type in {"image", "imgs"} for element in app) == 4
    app.query_params["guide"] = "LOWTURN_FUNDAMENTALS.md"
    app.run()
    assert not app.exception
    assert app.selectbox[0].value == "基本面归因"


def test_public_case_links_to_rendered_synthetic_image_inside_tutorial():
    case = AppTest.from_string("from dashboard.views.methodology import render\nrender()")
    case.query_params["guide"] = "CASE_STUDY.md"
    case.run()
    assert not case.exception
    assert any("?guide=../examples/synthetic_demo/README.md" in block.value for block in case.markdown)
    example = AppTest.from_string("from dashboard.views.methodology import render\nrender()")
    example.query_params["guide"] = "../examples/synthetic_demo/README.md"
    example.run()
    assert not example.exception
    assert example.selectbox[0].value == "合成演示图表"
    assert sum(element.type in {"image", "imgs"} for element in example) == 1
    assert any("不代表真实投资业绩" in block.value for block in example.markdown)


def test_project_readme_is_readable_and_its_docs_links_stay_inside_tutorial():
    page = AppTest.from_string("from dashboard.views.methodology import render\nrender()")
    page.query_params["guide"] = "../README.md"
    page.run()
    assert not page.exception
    assert page.selectbox[0].value == "项目首页说明"
    assert any("?guide=USER_GUIDE.md" in block.value for block in page.markdown)
