from flask import Flask, render_template, request

from search_engine import search, semantic_search, documents

app = Flask(__name__)


@app.route('/')
def home():
    query = request.args.get('q', '').strip()
    method = request.args.get('method', 'keyword').strip().lower()
    if method not in ('keyword', 'semantic'):
        method = 'keyword'

    results = None
    if query:
        if method == 'semantic':
            results = semantic_search(query, top_x=10)
        else:
            results = search(query, top_x=10)

    return render_template(
        'index.html',
        query=query,
        method=method,
        results=results,
        total=len(documents),
    )


if __name__ == '__main__':
    app.run(debug=False)
