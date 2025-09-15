import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # adds src to path

from bs4 import BeautifulSoup
import re
import pandas as pd
import numpy as np
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import time
import warnings
warnings.filterwarnings('ignore')


def scraper_node(user_query: str):
    """
    Node: Scrape Amazon products for a given query and return top 5 results.
    """
    # --- Helper functions inside the node ---
    def get_amazon_search_html(search_term: str, silent: bool = True) -> str:
        chrome_options = Options()
        chrome_options.add_argument("--headless")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")
        chrome_options.add_argument("--disable-gpu")
        chrome_options.add_argument("--disable-extensions")
        chrome_options.add_argument("--disable-logging")
        chrome_options.add_argument("--log-level=3")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument("--user-agent=Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
        
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        
        try:
            if not silent:
                print(f"Searching for: {search_term}...")
            driver.get("https://www.amazon.in/")
            time.sleep(2)
            search_box = driver.find_element(By.ID, "twotabsearchtextbox")
            search_box.clear()
            search_box.send_keys(search_term)
            search_box.send_keys(Keys.RETURN)
            time.sleep(4)
            return driver.page_source
        except Exception as e:
            if not silent:
                print(f"Error: {e}")
            return ""
        finally:
            driver.quit()

    def extract_single_product_data(product_card) -> dict:
        product_data = {
            'asin': product_card.get('data-asin'),
            'product_description': None,
            'brand': None,
            'price': None,
            'rating': None,
            'number_of_reviews': None,
            'image_src': None,
            'product_url': None
        }
        try:
            title_element = product_card.find('h2', {'aria-label': True})
            if title_element and 'aria-label' in title_element.attrs:
                aria_label = title_element['aria-label']
                product_data['product_description'] = aria_label.replace('Sponsored Ad - ', '') if aria_label.startswith('Sponsored Ad - ') else aria_label
            
            if not product_data['product_description']:
                title_link = product_card.find('a', class_=re.compile('s-link-style'))
                if title_link:
                    h2_element = title_link.find('h2')
                    if h2_element:
                        span_text = h2_element.find('span')
                        if span_text:
                            product_data['product_description'] = span_text.get_text(strip=True)
            
            brand_element = product_card.find('span', class_='a-size-base-plus a-color-base')
            if brand_element:
                product_data['brand'] = brand_element.get_text(strip=True)
            else:
                product_data['brand'] = product_data['product_description'].split()[0] if product_data['product_description'] else None
            
            rating_element = product_card.find('span', class_='a-icon-alt')
            if rating_element:
                rating_match = re.search(r'(\d+\.?\d*)', rating_element.get_text(strip=True))
                if rating_match:
                    product_data['rating'] = float(rating_match.group(1))
            
            review_links = product_card.find_all('a', {'aria-label': True})
            for review_link in review_links:
                aria_label = review_link.get('aria-label', '')
                review_match = re.search(r'(\d+)\s+ratings?', aria_label)
                if review_match:
                    product_data['number_of_reviews'] = int(review_match.group(1))
                    break
            
            product_links = product_card.find_all('a', class_=re.compile('a-link-normal'))
            for link in product_links:
                href = link.get('href', '')
                if '/dp/' in href or 'sspa/click' in href:
                    product_data['product_url'] = href if href.startswith('http') else f"https://www.amazon.in{href}"
                    break
            
            img_element = product_card.find('img', class_='s-image')
            if img_element and 'src' in img_element.attrs:
                product_data['image_src'] = img_element['src']
            
            price_element = product_card.find('span', class_='a-price-whole')
            if price_element:
                price_text = price_element.get_text(strip=True)
                price_clean = re.sub(r'[,\s]', '', price_text)
                try:
                    price_num = int(price_clean)
                    price_symbol = product_card.find('span', class_='a-price-symbol')
                    if price_symbol:
                        product_data['price'] = f"{price_symbol.get_text(strip=True)}{price_num}"
                    else:
                        product_data['price'] = price_num
                except ValueError:
                    product_data['price'] = price_text
        except Exception:
            pass
        return product_data

    def extract_all_products_data(html_content: str) -> list:
        soup = BeautifulSoup(html_content, 'html.parser')
        product_cards = []
        selectors = ['[data-component-type="s-search-result"]', '.s-result-item', '[data-asin]', '.s-widget-container']
        for selector in selectors:
            cards = soup.select(selector)
            if cards:
                filtered_cards = [card for card in cards if card.find('img', class_='s-image') or card.find('h2') or card.get('data-asin')]
                if filtered_cards:
                    product_cards = filtered_cards
                    break
        all_products = []
        for i, card in enumerate(product_cards[:20]):
            product_data = extract_single_product_data(card)
            if product_data['product_description'] or product_data['asin'] or product_data['image_src']:
                all_products.append(product_data)
        return all_products

    def boost_results(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        boosted_scores = []
        for i in range(len(df)):
            rating_score = float(df['rating'].iloc[i]) / 5.0 if 'rating' in df.columns and not pd.isna(df['rating'].iloc[i]) else 0.0
            review_score = np.log1p(float(df['number_of_reviews'].iloc[i])) / np.log1p(1000) if 'number_of_reviews' in df.columns and not pd.isna(df['number_of_reviews'].iloc[i]) else 0.0
            boosted_scores.append(1.0 + 0.6*rating_score + 0.4*review_score)
        df = df.copy()
        df['boosted_score'] = boosted_scores
        return df.sort_values(by='boosted_score', ascending=False)

    # --- Node logic ---
    html = get_amazon_search_html(user_query)
    products = extract_all_products_data(html)
    if not products:
        return "Can't find similar product in Amazon"
    
    df = pd.DataFrame(products)
    df = boost_results(df)
    df.drop(["boosted_score", "asin", "number_of_reviews"], axis=1, errors='ignore', inplace=True)
    return df.head(5).to_dict(orient="records")
