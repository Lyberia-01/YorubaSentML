import re

from bs4 import BeautifulSoup
import unicodedata


#Removing the html strips
def strip_html(text):
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text()

#Removing the square brackets
def remove_between_square_brackets(text):
    return re.sub('\[[^]]*\]', '', text)

#remove diacritics
def remove_diacritics(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')

#Removing the noisy text
def denoise_text(text):
    text = strip_html(text)
    text = remove_between_square_brackets(text)
    text = remove_diacritics(text)
    return text


def clean_data(data):
  #capitalization to lowercase
  data = data.lower()

  #clearing punctuation & unnecessary marks
  data = re.sub('[,\.!?:()"]', '', data)
  data = re.sub('(\s*)rt(\s*)', '',data)
  data = re.sub('(\s*)@user(\s*)', '', data)
  data= re.sub(r"#\w+", "", data)
  
  #cleaning extra spaces
  data = data.strip()

  data = denoise_text(data)

  return data