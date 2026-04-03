import math

class Retrieve:
    
    # Create new Retrieve object ​storing index and term weighting 
    # scheme. (You can extend this method, as required.)
    def __init__(self,index, term_weighting): 
        self.index = index
        self.term_weighting = term_weighting
        self.num_docs = self.compute_number_of_documents()
        
    def compute_number_of_documents(self):
        self.doc_ids = set() 
        for term in self.index:
            self.doc_ids.update(self.index[term])
        return len(self.doc_ids)
    
    """
    
    self.num_docs == |D|
    term_freq == tf
    doc_freq == df
    
    """
    
    #Calculate term weight based on self.term_weighting
    def calculate_term_weight(self, term_freq, doc_freq):
        if self.term_weighting == 'binary':
            return 1 # Always 1 if term present
        elif self.term_weighting == 'tf':
            return term_freq #TF
        elif self.term_weighting == 'tfidf':
            if doc_freq == 0: #Avoid division of 0
                return 0
            # IDF = Log10 ( |D| / df )
            idf = math.log(self.num_docs / doc_freq)
            return term_freq * idf # TF.IDF
        
    def cosine_similarity(self, query, doc_id):
        
        #Get query vector
        query_vector = {}
        for term in query:
            if term not in query_vector:
                query_vector[term] = 0
            query_vector[term] += 1 #Term frequency for each term in query
        
        #Apply weight to each term in query vector
        for term in query_vector:
            doc_freq = len(self.index.get(term, {})) #Document frequency containing the term
            #Apply term weight (binary, tf or tfidf)
            query_vector[term] = self.calculate_term_weight(query_vector[term], doc_freq)
            
        #Get document vector
        document_vector = {}
        for term in query:
            if ((term in self.index) and        #If term exist in inverted index
                (doc_id in self.index[term])):  #If document doc_id contains the term
                    term_freq = self.index[term][doc_id] #Term frequency of the term in document doc_id
                    doc_freq = len(self.index.get(term, {})) #Document frequency containing the term
                    
                    #Apply term weight (binary, tf or tfidf)
                    document_vector[term] = self.calculate_term_weight(term_freq, doc_freq)
                
        """
        
        #Cosine similarity calculation
        #Numerator == Dot product of query_vector and document_vector
        #Denominator == Dot product of length of vectors (query & document)
        
        """
        
        #Numerator calculation
        numerator = 0
        for term in query_vector:
            if term in document_vector:
                numerator += query_vector[term] * document_vector[term]
                
        #Denominator calculation
        query_vector_length = math.sqrt(sum(weight ** 2 for weight in query_vector.values()))
        document_vector_length = math.sqrt(sum(weight ** 2 for weight in document_vector.values()))
        
        #Avoid division of 0
        if (query_vector_length == 0) or (document_vector_length == 0):
            return 0
        
        #Compute cosine similarity
        return numerator / (query_vector_length * document_vector_length)
        
    # Method performing retrieval for a single query (which is 
    # represented as a list of preprocessed terms).​ Returns list 
    # of doc ids for relevant docs (in rank order).
    def for_query(self, query):
        
        cosine_similarity_results = {}
        
        for term in query:
            if term in self.index:
                for doc_id in self.index[term]:
                    if doc_id not in cosine_similarity_results:
                        
                        #Calculate similarity for each document
                        cosine_similarity_results[doc_id] = self.cosine_similarity(query, doc_id)
                        
        #Convert dictionary to tuple
        #Sort by similarity results
        #Descending order
        sorted_docs = sorted(cosine_similarity_results.items(), key=lambda x:x[1], reverse=True)
        
        #Return the top 10 doc_id
        return [doc_id for doc_id, _ in sorted_docs[:10]]
    
    