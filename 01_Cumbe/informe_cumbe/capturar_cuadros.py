from playwright.sync_api import sync_playwright
url = "file:///C:/Users/pedri/Desktop/DGM/01_Cumbe/informe_cumbe/informe_cumbe.html"
F = "C:/Users/pedri/Desktop/DGM/01_Cumbe/informe_cumbe/figuras/"
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge"); pg = b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
    pg.goto(url); pg.locator("#anim").scroll_into_view_if_needed()
    pg.wait_for_timeout(9000); pg.locator("#anim").screenshot(path=F + "anim_sin_desfogues.png")
    pg.click("#b-con"); pg.wait_for_timeout(10000); pg.locator("#anim").screenshot(path=F + "anim_con_desfogues.png")
    b.close()
