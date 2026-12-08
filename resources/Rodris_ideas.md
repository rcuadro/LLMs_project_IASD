### Did you like the paper? Did you find it interesting? Be honest.
Yes, I did like it, specially for three reasons:
- The simplicity of it's ideas, in the sense that it's easy to understand, to the point that inn hindsight it looks obvious (it is not, ofc).
- The training-free and architecture-agnostic improvements, which make the technique applicable to any and all models.
- The connection between LLM and computer architecture techniques (speculative execution vs speculative decoding).

### What are the most important things you learned from the paper? Why are they important?
- Techniques used in other areas of CS may be applied to AI. Old ideas proven by years of execution can be very valuable. They save us resources, both in thinking and in the computational sense.



### Do the lessons learned generalize beyond the specific task? Do they contribute toward building an important system or application?


### Is the experimental setup satisfying? Are any experiments missing? Is any obvious or important baseline absent?
I think that no more experiments are needed, but feel like out second one (comparison of same architectures over different datasets) is REALLY interesting in this setting and would have completed the picture. However, they prove it works for models of the same family, which I think is the scope of the paper. 

Besides, the amount of experimental data is abudant and more than sufficient (in my opinion).


### Is the problem or approach well motivated?
Motivation is obviously there: inference times are a huge bottleneck in LLM systems, anything we can do to improve them is welcome. Also, hybrid systems where underused GPUs are taken advantage to speculatively decode queries can improve response times further when the system is not saturated

### Are you convinced by the results? Why?
I am convinced, and think that they are very interesting. One caveat that isn't really mentioned much is the potential increase in memory usage by the smaller model, but I acknowledge that it is quite negligible when compared to the bigger one.


### Is the writing clear? Is the paper well structured?
The writting is very clear, it in fact felt easy to read. Explanations are on point, and the ideas are well motivated. It's a very satisfying read over all. Also, the selection between what went into the body of the paper and what went to the appendices is very well chosen, separating the mathematical proofs, non-relevant experiments, etc, so that they do not clutter the important part.
