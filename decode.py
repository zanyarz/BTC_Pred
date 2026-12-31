import pandas as pd

def decode(url):
    df = pd.read_html(url, header=0)[0]

    grid = {(int(x), int(y)): c
            for x, c, y in df.values}

    max_x = max(x for x, y in grid)
    max_y = max(y for x, y in grid)

    for y in range(max_y, -1, -1):
        print(''.join(grid.get((x, y), ' ')
                      for x in range(max_x + 1)))
decode("https://docs.google.com/document/d/e/2PACX-1vSvM5gDlNvt7npYHhp_XfsJvuntUhq184By5xO_pA4b_gCWeXb6dM6ZxwN8rE6S4ghUsCj2VKR21oEP/pub")
#decode("https://docs.google.com/document/d/e/2PACX-1vTMOmshQe8YvaRXi6gEPKKlsC6UpFJSMAk4mQjLm_u1gmHdVVTaeh7nBNFBRlui0sTZ-snGwZM4DBCT/pub")
