var bonus ={
    type: jsPsychSurveyMultiChoice, 
    // Give the multishot display.
    preamble: `<div style="max-width: 600px; margin: auto; line-height: 2; text-align: left;">
    <h2><span style="color:blue">Rules of payment, Bonus, and Prize!</span></h2>

    The task is divided into three phases with increasing difficulty.

    <h3><span style="color:blue">We won't be able to pay you, if you ... </span></h3>
    <p> ... use Large Language Models (e.g., ChatGPT) to help with the completion.</p>
    <p> ... OR do not accurately complete 75% of the simplest preambles.</p>
    <p> ... OR leave more than 10% of the trials blank. </p>

    <h3><span style="color:blue">Bonus structure</span></h3>
    <p> In Phase 1, you will receive a bonus of $0.10 for each accurate completion for the tested sentences. </p>
    <p> In Phase 2, you will receive a bonus of $0.15 for each accurate completion for the tested sentences. </p>
    <p> In Phase 3, you will receive a bonus of $0.20 for each accurate completion for the tested sentences. </p>

    <h3><span style="color:blue">FINAL PRIZE!</span></h3>
    <p><strong>We will rank the accuracy of all participants in the study and grant the top 10% a $20 prize!
    Please try your best to crack the code behind the task!</strong></p>

    </div>`,
    questions: [{prompt: 'Do you agree with the payment design here?',
        name: 'payment',
        options: ['I agree and am ready to start the experiment.',
            'I don\'t agree and I am exiting the experiment now.'],
        required: true}],
};