import re
def clean(q):
 return ' '.join(re.findall("[a-z']+",q.lower().replace('\u2019',"'")))
