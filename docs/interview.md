# Explaining InspectIQ

## One minute in English

I built InspectIQ to help a person check one product photo for a visible defect. A part can look fine from one side and damaged from another. That is why I label each view separately but keep all views of one part in the same split. I wrote three CNNs with three, four and five blocks to compare detail and capacity under the same training rules. I use validation data to choose a checkpoint and a decision threshold. I freeze both before testing. The Streamlit app supports one image or a batch, and Grad-CAM helps a reviewer see what influenced the score. I verified the software with synthetic fixtures, including a Docker run. I audited 40,000 Real-IAD views, excluding near duplicates and conflicting masks, and split them by specimen. GPU training is pending, so I have not reported real performance yet.

## One minute in Hinglish

Maine InspectIQ banaya hai taaki inspector ek product ki photo mein visible defect check kar sake. Ek side se part normal lag sakta hai aur doosri side par scratch dikh sakta hai. Isliye har view ka label alag hai, lekin ek part ke saare views same split mein rehte hain. Maine teen, chaar aur paanch blocks wale CNNs banaye hain. Sabke training rules same hain. Validation par checkpoint aur threshold choose karke unhe lock karte hain. Phir test set par missed defects aur false alarms dekhte hain. Streamlit mein single aur batch inspection hai. Grad-CAM se score par asar daalne wale areas samajh aate hain. Synthetic inputs par software aur Docker check kiya hai. Real-IAD ki 40,000 images ka data audit complete hai. GPU training aur actual performance evaluation abhi pending hain.

## Ten questions

1. **Why a custom split?** Supervised learning needs both classes in training. The original anomaly protocol can train only on normal views.
2. **Why group by specimen?** A second camera angle of a training part could make validation misleadingly easy.
3. **Why three depths?** Extra layers learn broader context, while repeated pooling can hide small defects.
4. **Why one logit?** There are two outcomes. Sigmoid converts the logit into a bounded score.
5. **Why weight BCE?** It increases the contribution of rare positives using only training counts.
6. **Why average precision?** It summarizes precision and recall across thresholds when positives are rare.
7. **Why tune a cutoff?** A default 0.5 may miss important positives. Validation F1 gives a reproducible operating point.
8. **What is a false negative?** A visibly defective photo marked normal. Report misses per 100 actual defective views.
9. **Can Grad-CAM locate every flaw?** No. It highlights coarse model evidence and can emphasize irrelevant cues.
10. **What has been proven?** Offline engineering checks passed. Real-world performance remains unknown.

## CV bullets

- Implemented three custom PyTorch CNN depths and a grouped supervised evaluation workflow with MLflow tracking.
- Built a Streamlit inspector supporting up to 20 files, Grad-CAM and per-file CSV exports.
- Exercised three-model training on synthetic fixtures and verified CPU Docker inference and browser interactions.
