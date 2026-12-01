
var multishot ={
    type: jsPsychSurveyText, 
    // Give the multishot display.
    preamble: `<div style="max-width: 600px; margin: auto; line-height: 2; text-align: left;">
    <h2>Now let's look at some examples.</h2>
    <p><strong>Preamble 1: The girl...</strong></p>
    <p><span style="color:green">Correct completion:</span> opened the door.</p>
    <p>----------------------------------------</p>
    
    <p><strong>Preamble 2: The girl that the boy...</strong></p>
    <p><span style="color:green">Correct completion:</span> liked opened the door.</p>
    <p><span style="color:red">Incorrect completion:</span> opened liked the door. (incorrect meaning) </p>
    <p><span style="color:red">Incorrect completion:</span> opened the door. (incorrect completion) </p>
    <p>----------------------------------------</p>

    <p><strong>Preamble 3: The girl that the boy that the teacher...</strong></p>
    <p><span style="color:green">Correct completion:</span> greeted liked opened the door.</p>
    <p><span style="color:red">Incorrect completion:</span> cooked mailed opened the door. (incorrect meaning)</p>
    <p><span style="color:red">Incorrect completion:</span> liked opened the door. (incorrect completion) </p>
    <p>----------------------------------------</p>
    
    <p><strong>Preamble 4: The girl that the boy that the teacher that the principal...</strong></p>
    <p><span style="color:green">Correct completion:</span> hired greeted liked opened the door.</p>
    <p><span style="color:red">Incorrect completion:</span> greeted liked opened the door. (incorrect completion) </p>
    <p><span style="color:red">Incorrect completion:</span> liked opened the door. (incorrect completion) </p>
    <p>----------------------------------------</p>

    <p><strong>Preamble 5: The girl that the boy that the teacher that the principal that the school...</strong></p>
    <p><span style="color:green">Correct completion:</span> respected hired greeted liked opened the door.</p>
    <p><span style="color:red">Incorrect completion:</span> greeted liked opened the door. (incorrect completion)</p>
    <p><span style="color:red">Incorrect completion:</span> liked opened the door. (incorrect completion)</p>
    <p>----------------------------------------</p>
    
    </div>`,
    questions: [{prompt: `<div style="max-width: 800px; margin: auto; line-height: 2;">
        <p>Let's practice! Given another preamble, type the continuation.</p>
        <p><strong>The tip that the waiter that the customer...</strong></p></div>`, 
        required: true,
        rows: 4}],
    
    button_label: `Continue`,
    on_load: function(){
        window.scrollTo(0,0)
      },
    on_finish: function(data) {
        data.preamble = 'The tip that the waiter that the customer';
        data.response_text = data.response.Q0;
}};


/* /// The following codes include reinforcement design and especially the reasoning part.///*/

var practice1 = {
    type: jsPsychSurveyText, 
    // Give the multishot display.
    preamble: `<div style="max-width: 800px; margin: auto; line-height: 2;">
    <h2>Now let's do some practice!</h2>
    <p>Given the sentence preamble <strong> The girl that the boy...</strong>, 
    you should complete this sentence by regarding <strong> the boy </strong> as the beginning of a relative clause,
    and adding a verb phrase that connects <strong> the girl </strong>. So a correct completion could be
    <strong> liked opened the door. </strong> and the whole sentence is <strong> The girl that the boy liked opened the door. </strong>,
    which is a grammatical and complete English sentence. </p></div>`,
    questions: function(){
      return [{prompt: `<div style="max-width: 800px; margin: auto; line-height: 2;">
        <p>Let's practice! Given another preamble, type the continuation.</p>
        <p><strong>The father that the teacher...</strong></p></div>`, rows: 4}]},
    
    on_finish: function(data) {
        data.preamble = 'The father that the teacher';
        data.response_text = data.response.Q0;
    }};


var practice2 = {
    type: jsPsychSurveyMultiChoice, 
    // Give the multishot display.
    preamble: `<div style="max-width: 800px; margin: auto; line-height: 2;">
    <h2>Now let's do another practice!</h2>
    <p>If the preamble gets longer, say, <strong>The girl that the boy that the teacher...</strong>,
    a correct completion could be <strong>greeted liked opened the door.</strong> Let's unpack the sentence 
    <strong>The girl that the boy that the teacher greeted liked opened the door.</strong>to see why it is correct in English. </p>
    
    <p> This sentence has three clauses: </p>
    <p> The girl opened the door. </p>
    <p> The boy liked the girl. </p>
    <p> The teacher greeted the boy. </p>
    <p> All clauses make sense and are complete, which makes the longer and more compact sentence a correct completion.</p>
    
    </div>`,
    questions:[{prompt: `<div style="max-width: 800px; margin: auto; line-height: 2;">
        <p>Let's practice!</p>
        <p>Given the preamble, <strong>The father that the teacher that the principal that the school...</strong>, which one is the correct continuation? </p></div>`,
        name: 'practice2',
        options: ['respected called answered the phone.','respected hired called answered the phone.','respected answered the phone.','None is correct.'],
        required: true
}],
    on_finish: function(data) {
        data.preamble = 'The father that the teacher that the principal that the school';
        data.response_text = data.response.practice2;
    }};


// Feedback for correct response
var practice2_correct_feedback = {
    type: jsPsychHtmlKeyboardResponse,
    stimulus: `<div style="max-width: 800px; margin: auto; line-height: 2;">
        <h2><span style="color:green">Correct!</span></h2>
        <p>You selected the right answer.</p>
        <p>Press any key to continue.</p>
    </div>`
};

// Feedback for incorrect response
var practice2_incorrect_feedback = {
    type: jsPsychHtmlKeyboardResponse,
    stimulus: `<div style="max-width: 800px; margin: auto; line-height: 2;">
        <h2><span style="color:red">Oops! That is not quite right.</span></h2>
        <p>The correct answer is B: <strong>respected hired called answered the phone.</strong></p>
        <p>This sentence has four clauses:</p>
        <ul>
            <li>The father answered the phone.</li>
            <li>The teacher called the father.</li>
            <li>The principal hired the teacher.</li>
            <li>The school respected the principal.</li>
        </ul>
        <p>All clauses are complete, making this the correct continuation.</p>
        <p>Press any key to continue.</p>
    </div>`
};

// Conditional timeline based on response
var practice2_conditional = {
    timeline: [practice2_correct_feedback],
    conditional_function: function() {
        var data = jsPsych.data.get().last(1).values()[0];
        return data.response.practice2 === 'respected hired called answered the phone.';
    }
};

var practice2_conditional_incorrect = {
    timeline: [practice2_incorrect_feedback],
    conditional_function: function() {
        var data = jsPsych.data.get().last(1).values()[0];
        return data.response.practice2 !== 'respected hired called answered the phone.';
    }
};
