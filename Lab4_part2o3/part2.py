import sklearn
from sklearn.datasets import load_files


moviedir = r'C:\Users\julia\OneDrive\Skrivbord\TNM108\Lab4\movie_reviews'
movie = load_files(moviedir, shuffle=True)

print(len(movie.data))

print(movie.target_names)

print(movie.data[0][:500])

print(movie.filenames[0])

print(movie.target[0])


from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import nltk


#real movie reviews
from sklearn.model_selection import train_test_split
docs_train, docs_test, y_train, y_test = train_test_split(
    movie.data, movie.target,
    test_size=0.20, random_state=12
)

movieVzer = CountVectorizer(
    min_df=2,
    tokenizer=nltk.word_tokenize,
    max_features=3000
)
docs_train_counts = movieVzer.fit_transform(docs_train)

print(docs_train_counts.shape)


movieTfmer = TfidfTransformer()
docs_train_tfidf = movieTfmer.fit_transform(docs_train_counts)
print(docs_train_tfidf.shape)

docs_test_counts = movieVzer.transform(docs_test)
docs_test_tfidf = movieTfmer.transform(docs_test_counts)

from sklearn.naive_bayes import MultinomialNB
clf = MultinomialNB()
clf.fit(docs_train_tfidf, y_train)

y_pred = clf.predict(docs_test_tfidf)

print(sklearn.metrics.accuracy_score(y_test, y_pred))


from sklearn.pipeline import Pipeline

text_clf = Pipeline([
    ('vect', CountVectorizer()),
    ('tfidf', TfidfTransformer()),
    ('clf', MultinomialNB()),
])

text_clf.fit(docs_train, y_train)
predicted = text_clf.predict(docs_test)

print("Pipeline accuracy:", sklearn.metrics.accuracy_score(y_test, predicted))

from sklearn.model_selection import GridSearchCV

parameters = {
    'vect__ngram_range': [(1, 1), (1, 2)],
    'tfidf__use_idf': (True, False),
    'clf__alpha': (1e-2, 1e-3),
}

gs_clf = GridSearchCV(text_clf, parameters, n_jobs=-1)

gs_clf.fit(docs_train, y_train)

print("Best cross-validation score:", gs_clf.best_score_)

print("Best parameters:")
print(gs_clf.best_params_)

predicted = gs_clf.predict(docs_test)

print("Grid search test accuracy:",
      sklearn.metrics.accuracy_score(y_test, predicted))