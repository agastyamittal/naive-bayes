import numpy as np

class NaiveBayes:
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        self.mean = np.zeros((n_classes, n_features), dtype=np.float64)
        self.variances = np.zeros((n_classes, n_features), dtype=np.float64)
        self.priors = np.zeros(n_classes, dtype=np.float64)
        
        for clas in self.classes:
            X_clas = X[clas == y]
            self.mean[clas,:] = X_clas.mean(axis = 0)
            self.variances[clas,:] = X_clas.var(axis = 0)
            self.priors[clas] = X_clas.shape[0] / float(n_samples)
        
    def predict(self, X):
        y_pred = [self.helpPredict(x) for x in X]
        return y_pred
    
    def helpPredict(self, x):
        posts = []
        for idx, clas in enumerate(self.classes):
            prior = np.log(self.priors[idx])
            class_cond = np.sum(np.log(self.pdf(idx, x)))
            post = prior + class_cond
            posts.append(post)
        return self.classes[np.argmax(posts)]
            
    def pdf(self, class_idx, x):
        mean = self.mean[class_idx]
        variance = self.variances[class_idx]
        num = np.exp(-(x - mean) ** 2 / (2 * variance))
        den = np.sqrt(2 * np.pi * variance)
        return num / den