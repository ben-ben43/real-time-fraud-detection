from river import compose
from river import preprocessing
from river import tree

def get_model():    
    model = compose.Pipeline(
        ('scale', preprocessing.StandardScaler()),
        ('tree', tree.HoeffdingTreeClassifier())
    )
    return model