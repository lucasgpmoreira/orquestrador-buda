import requests
from bs4 import BeautifulSoup, Tag
import re
import json
from tqdm import tqdm

def extract_questions(soup, page_url):
    questions = []
    current_question = None
    current_table_text = None

    # Regex pattern to match all specified blue color styles
    color_style_pattern = re.compile(
        r'COLOR:\s*(#0000ff|#4562c3|#4b72e3|rgb\(\s*0\s*,\s*0\s*,\s*255\s*\)|rgb\(\s*69\s*,\s*98\s*,\s*195\s*\)|rgb\(\s*9\s*,\s*0\s*,\s*255\s*\))',
        re.IGNORECASE
    )

    # Regex pattern to match specified blue hex colors in font tags
    font_color_pattern = re.compile(r'^#(0000ff|4562c3|4b72e3)$', re.IGNORECASE)

    for element in soup.find_all():
        if isinstance(element, Tag):
            if element.name == 'p' and 'class' in element.attrs and '바탕글' in element['class']:
                text = element.get_text(strip=True)
                # Check if this is a question (starts with a number followed by a dot)
                match = re.match(r'(\d+)\.\s*(.*)', text)
                if match:
                    if current_question:
                        questions.append(current_question)
                    current_question = {
                        'question_number': match.group(1),
                        'instruction': match.group(2).strip(),
                        'output': None
                    }
                    # Check next element for table
                    next_element = element.find_next_sibling()
                    if next_element and next_element.name == 'table':
                        current_table_text = next_element.get_text(' ', strip=True)
                        # Move the pointer past the table
                        element = next_element
                    else:
                        current_table_text = None
                else:
                    # Check if it's an answer option
                    option_text = element.get_text(strip=True)
                    option_match = re.match(r'([①-④])\.?\s*(.*)', option_text)
                    if option_match:
                        option_number = option_match.group(1)
                        option_content = option_match.group(2)
                        # Check for blue color in style attributes
                        blue_spans = element.find_all(style=color_style_pattern)
                        # If not found, check font tags with color attribute
                        if not blue_spans:
                            blue_spans = element.find_all('font', color=font_color_pattern)
                        if blue_spans:
                            blue_text = blue_spans[0].get_text(strip=True)
                            # Remove the option number from the blue text if present
                            blue_text_clean = re.sub(r'^[①-④]\s*', '', blue_text)
                            if current_question:
                                current_question['output'] = blue_text_clean
                                # If there was a table, prepend its text to instruction
                                if current_table_text:
                                    current_question['instruction'] = f"{current_question['instruction']} - {current_table_text}"
                                    current_table_text = None
            elif element.name == 'table' and current_question:
                # Capture table text if it's part of the answer (after instruction)
                current_table_text = element.get_text(' ', strip=True)

    # Add the last question if any
    if current_question:
        questions.append(current_question)

    # Filter out any questions without output
    questions = [q for q in questions if q['output'] is not None]

    # Convert to the desired format
    formatted_questions = []
    for q in questions:
        formatted_questions.append({
            "instruction": q['instruction'],
            "output": q['output']
        })
    return formatted_questions


def extract_answer_from_buffer(buffer, blue_spans):
    """
    Recebe um bloco de linhas (pós-pergunta) e tenta encontrar a resposta azul.
    Se houver ▣, concatena. Caso nenhuma alternativa azul, retorna com NO_ALTERNATIVES.
    """
    all_text = " ".join(buffer)
    for line in buffer:
        for span_text in blue_spans:
            if span_text in line:
                # mantém texto completo, mesmo que tenha ▣
                return span_text
    # fallback
    return "NO_ALTERNATIVES " + (buffer[0] if buffer else "")


def get_post_links(category_url):
    resp = requests.get(category_url)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    links = set()
    for area_common in soup.find_all("div", class_="area-common"):
        for a in area_common.find_all("a", href=True):
            href = a['href']
            if re.fullmatch(r"/\d+", href):
                if href == 8:
                    print(href)
                links.add("https://cloudwater.tistory.com" + href)
    return list(links)

def scrape_category(base_category_url, max_pages=3):
    post_urls = []
    for i in range(1, max_pages+1):
        page_url = f"{base_category_url}?page={i}"

        post_urls.extend(get_post_links(page_url))

    all_data = []
    for url in tqdm(post_urls, desc="Scraping posts"):
        try:
            if url == 'https://cloudwater.tistory.com/8':
                print(url)
            r = requests.get(url, timeout=10)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            items = extract_questions(soup, url)
            all_data.extend(items)
        except Exception as e:
            print(f"  Erro em {url}: {e}")
    return all_data

if __name__ == "__main__":
    CATEGORY_URL = """https://cloudwater.tistory.com/category/%ED%8F%AC%EA%B5%90%EC%82%AC%EA%B3%A0%EC%8B%9C%20%EA%B3%B5%EB%B6%80%EB%B0%A9/%ED%8F%AC%EA%B5%90%EC%82%AC%EA%B3%A0%EC%8B%9C%20%EA%B8%B0%EC%B6%9C%EB%AC%B8%EC%A0%9C"""

    data = scrape_category(CATEGORY_URL, max_pages=3)
    with open("questoes-budismo-finetune.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"\n✅ {len(data)} exemplos salvos em questoes-budismo-finetune.json")
