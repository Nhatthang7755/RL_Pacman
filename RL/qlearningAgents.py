# qlearningAgents.py
# ------------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
#
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from game import *
from learningAgents import ReinforcementAgent
from featureExtractors import *

import random,util,math
import os, pickle, math
class QLearningAgent(ReinforcementAgent):
    """
      Q-Learning Agent

      Functions you should fill in:
        - computeValueFromQValues
        - computeActionFromQValues
        - getQValue
        - getAction
        - update

      Instance variables you have access to
        - self.epsilon (exploration prob)
        - self.alpha (learning rate)
        - self.discount (discount rate)

      Functions you should use
        - self.getLegalActions(state)
          which returns legal actions for a state
    """
    def __init__(self, **args):
        "You can initialize Q-values here..."
        ReinforcementAgent.__init__(self, **args)

        self.QValues = util.Counter() #indexed by state and action

    def getQValue(self, state, action):
        """
          Returns Q(state,action)
          Should return 0.0 if we have never seen a state
          or the Q node value otherwise
        """
        return self.QValues[state, action]


    def computeValueFromQValues(self, state):
        """
          Returns max_action Q(state,action)
          where the max is over legal actions.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return a value of 0.0.
        """
        values = [self.getQValue(state, action) for action in self.getLegalActions(state)]
        if (values):
            return max(values)
        else:
            return 0.0

    def computeActionFromQValues(self, state):
        legal_actions = self.getLegalActions(state)
        if not legal_actions:
            return None
        # lấy Q tốt nhất
        best = self.getValue(state)
        best_actions = [a for a in legal_actions if self.getQValue(state, a) == best]
        return random.choice(best_actions)

    def getAction(self, state):
        legalActions = self.getLegalActions(state)
        if not legalActions:
            return None
        if util.flipCoin(self.epsilon):
            return random.choice(legalActions)
        return self.getPolicy(state)

    def update(self, state, action, nextState, reward):
        """
          The parent class calls this to observe a
          state = action => nextState and reward transition.
          You should do your Q-Value update here

          NOTE: You should never call this function,
          it will be called on your behalf
        """
        newQValue = (1 - self.alpha) * self.getQValue(state, action) #new Qvalue
        newQValue += self.alpha * (reward + (self.discount * self.getValue(nextState)))
        self.QValues[state, action] = newQValue

    def getPolicy(self, state):
        return self.computeActionFromQValues(state)

    def getValue(self, state):
        return self.computeValueFromQValues(state)


class PacmanQAgent(QLearningAgent):
    def __init__(self, epsilon=0.05, gamma=0.8, alpha=0.2, numTraining=0,
                 save=None, load=None,
                 eps_init=None, eps_final=None, eps_decay=None,
                 alpha_init=None, alpha_final=None, alpha_decay=None,
                 **args):

        QLearningAgent.__init__(self, epsilon=epsilon, gamma=gamma,
                                alpha=alpha, numTraining=numTraining, **args)
        self.index = 0
        self.saveFile, self.loadFile = save, load

        if self.loadFile and os.path.exists(self.loadFile):
            try:
                with open(self.loadFile, "rb") as f:
                    self.QValues = pickle.load(f)
                print(f"[PacmanQAgent] Loaded Q-table from {self.loadFile}")
            except Exception as e:
                print("[PacmanQAgent] Load failed:", e)

        # ---- ÉP KIỂU VỀ float ----
        def _f(x): 
            return float(x) if x is not None else None

        # đảm bảo các tham số base cũng là float
        self.epsilon = float(self.epsilon)
        self.alpha   = float(self.alpha)
        self.discount = float(self.discount)

        self.eps_init   = _f(eps_init)   or self.epsilon
        self.eps_final  = _f(eps_final)  or self.epsilon
        self.eps_decay  = _f(eps_decay)  # có thể None

        self.alpha_init  = _f(alpha_init)  or self.alpha
        self.alpha_final = _f(alpha_final) or self.alpha
        self.alpha_decay = _f(alpha_decay)

    def startEpisode(self):
        ReinforcementAgent.startEpisode(self)
        if self.eps_decay is not None:
            self.epsilon = max(self.eps_final, self.epsilon * self.eps_decay)
        if self.alpha_decay is not None:
            self.alpha = max(self.alpha_final, self.alpha * self.alpha_decay)

    def final(self, state):
        QLearningAgent.final(self, state)
        if self.episodesSoFar == self.numTraining and self.saveFile:
            try:
                with open(self.saveFile, "wb") as f:
                    pickle.dump(self.QValues, f)
                print(f"[PacmanQAgent] Saved Q-table to {self.saveFile}")
            except Exception as e:
                print("[PacmanQAgent] Save failed:", e)
   


class ApproximateQAgent(PacmanQAgent):
    """
       ApproximateQLearningAgent

       You should only have to overwrite getQValue
       and update.  All other QLearningAgent functions
       should work as is.
    """
    def __init__(self, extractor='IdentityExtractor', **args):
        self.featExtractor = util.lookup(extractor, globals())()
        PacmanQAgent.__init__(self, **args)
        self.weights = util.Counter()

    def getWeights(self):
        return self.weights

    def getQValue(self, state, action):
        """
          Should return Q(state,action) = w * featureVector
          where * is the dotProduct operator
        """

        features = self.featExtractor.getFeatures(state,action)
        QValue = 0.0

        for feature in features:
            QValue += self.weights[feature] * features[feature]

        return QValue

    def update(self, state, action, nextState, reward):
        """
           Should update your weights based on transition
        """
        QValue = 0
        difference = reward + (self.discount * self.getValue(nextState) - self.getQValue(state, action))
        features = self.featExtractor.getFeatures(state, action)

        for feature in features:
          self.weights[feature] += self.alpha * features[feature] * difference


    def final(self, state):
        "Called at the end of each game."
        # call the super-class final method
        PacmanQAgent.final(self, state)

        # did we finish training?
        if self.episodesSoFar == self.numTraining:
            # you might want to print your weights here for debugging
            "*** YOUR CODE HERE ***"
            pass
