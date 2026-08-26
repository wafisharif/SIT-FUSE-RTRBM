# Meeting prep -- 2026-08-24 (with Nick)

## Summary

Since the last check-in, the main work was going through every comment Nick left on the Overleaf draft and addressing each one directly in the text -- terminology, flow, a couple of overclaims around IIC, missing acronym expansions, and an internal class name that shouldn't have been named in the paper. Also caught and fixed one leftover numerical inconsistency between two sections while doing a full re-read. Paper should be in good shape for Nick's second pass now; the one open item is making sure the appendix code links are properly anonymized before it goes anywhere near reviewers.

## Terminology and framing

Nick suggested "self-supervised" over "unsupervised" in the abstract's opening claim, since that's the term he's using in his own recent work and it's arguably more precise for this class of method. Went with his convention -- updated the abstract and the title to match, so it's consistent throughout rather than just the one sentence. Also reworked the paragraph about subject-matter-expert labeling, which Nick flagged as not flowing well -- restructured it so the point about clinicians/biomechanists being central leads naturally into the point about hand-labeling being expensive, instead of the two ideas sitting side by side awkwardly.

The bigger rewrite was the paragraph about RBMs feeding into downstream clustering. Nick pointed out that's not actually a common general use of RBMs/DBNs in the field -- it's specifically how he's applied them through SIT-FUSE -- so that got reframed as SIT-FUSE's approach rather than a broad claim. He also wanted two things folded in: that temporal modeling matters for remote sensing questions too (so this is a genuine multi-domain extension, not a biomechanics-only fix, and we're just testing on biomechanical data first as a controlled starting point), and that per-frame analysis is still valuable in its own right -- a per-frame representation is exactly what a downstream time-aware system needs as input, whether the question is purely spatial or spatiotemporal. Rewrote that section with both points in.

## IIC claims

Nick pushed back twice on the same underlying claim, in two different sections: that IIC needs the encoder and clustering head trained jointly, and that freezing the encoder causes embeddings to collapse. In his own experience that's not generally true -- he regularly freezes encoders for IIC and it works fine, so this is more likely something specific to our setup (possibly just sample count at this data scale) than a property of freezing itself. Softened both instances so they report what we actually observed in our experiment rather than stating it as a general fact about IIC, and flagged that isolating freezing vs. sample count as the real cause needs more experimentation -- which is honest, since we haven't run that experiment yet.

## Clarity and small fixes

Nick's note on always expanding acronyms on first use was attached to MuJoCo specifically, so that got expanded (Multi-Joint dynamics with Contact). Went through the rest of the paper for the same issue since it's a general principle, not just a MuJoCo thing, and found two more: RBM was used unexpanded in the abstract before its real expansion in the intro, and BPTT was parenthesized without ever spelling out "backpropagation through time." Both fixed. PCA and MSE are technically also never expanded, but those are close to universal in ML, so left those as a judgment call rather than over-expanding standard terms.

Separately, removed a direct callout of an internal class name (SFTemporalDataset) from the data-handling section per Nick's note -- now just describes what the pipeline does rather than naming the implementation.

## Anonymization

While reviewing the appendix, the source code links still had Nick's GitHub username directly in the URL, under a title page that says "Anonymous authors" -- a real double-blind violation that would've been an easy, embarrassing catch for a reviewer. Replaced the direct links with a "code will be released upon acceptance" note, which is standard practice and needs zero extra infrastructure. If we'd rather have reviewers actually browse the code now, the alternative is mirroring both repos to an anonymized host, which is more setup.

## One more thing worth mentioning

While cross-checking all the numbers cited across the paper for consistency, found that the Conclusion still said the test/train silhouette gap was 0.002, while the Discussion section (already updated from earlier work) correctly said 0.004. Small thing, but worth flagging since it's exactly the kind of inconsistency a careful reviewer would catch -- fixed now.

---

## Q&A -- likely questions from Nick, with short answers

**Q: Why'd you go with "self-supervised" instead of "unsupervised"?**
A: You mentioned that's what you use in recent manuscripts, and since self-supervised is technically a subset of unsupervised that fits this method (the CD training signal comes from the data itself), went with your convention for consistency going forward.

**Q: Is the IIC-collapse thing actually resolved, or just reworded?**
A: Just reworded to be accurate -- we still don't know if it's freezing or sample count causing the collapse in our setup. That's flagged explicitly as needing more experimentation, not claimed as solved.

**Q: Did you check the rest of the paper for the same kind of issue after I flagged one spot?**
A: Yes -- went through every acronym in the document for first-use expansion, not just the one you pointed out, and found two more (RBM in the abstract, BPTT).

**Q: Is the code actually anonymized now?**
A: The direct GitHub links are gone from the appendix, replaced with a release-on-acceptance note. If you'd rather have it browsable now, we can set up an anonymized mirror instead.

**Q: Anything else change that I should know about?**
A: One numeric inconsistency between the Discussion and Conclusion sections (0.002 vs 0.004 on the test/train silhouette gap) -- caught it during a full consistency pass, now matches throughout.
